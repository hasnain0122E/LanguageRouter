#!/usr/bin/env python
# coding: utf-8

# # Smart Customer Support Language Router
# ### Natural Language Processing Project
# 
# **Course:** Natural Language Processing
# **Instructor:** Ma'am Mahnoor
# **Topic (from the project list):** Language Detection (English vs Urdu)
# 
# **One-line summary:** An NLP system that detects the language of a customer message
# (**English**, **Urdu** or **Roman Urdu**) and routes it to the support agent who speaks that language.
# 
# ---
# 
# **Problem statement.** Companies in Pakistan (banks, telecom, e-commerce, food delivery) receive customer
# messages in three forms: English, Urdu script (اردو) and Roman Urdu ("mera order nahi aya").
# When every message lands in one shared inbox, someone has to read each one and forward it by hand,
# which is slow. This system reads the message, detects its language automatically and sends it to the right team.
# 
# **Pipeline:** Input → Text preprocessing → Feature extraction (TF-IDF) → Naive Bayes classifier → Language + routing output

# ## Step 0: Import libraries
# Libraries used: **pandas** (data), **NLTK** (tokenization, stopwords, stemming, lemmatization),
# **scikit-learn** (TF-IDF, Naive Bayes, evaluation) and **matplotlib** (charts).

# In[1]:


# Standard libraries
import os
import re
import html
import zipfile
import urllib.request
import sys
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths (work no matter which folder you run the script from)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"
MODEL_PATH = OUTPUT_DIR / "model.json"
FRONTEND_PATH = PROJECT_ROOT / "frontend" / "index.html"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser(description="Smart Customer Support Language Router")
parser.add_argument("--show-charts", action="store_true", help="open each chart in a window as well as saving it")
parser.add_argument("--no-interactive", action="store_true", help="skip the 'type a message' test at the end")
ARGS = parser.parse_args()

import matplotlib
if not ARGS.show_charts:
    matplotlib.use("Agg")   # save charts to files without opening windows

# display() only exists inside Jupyter; fall back to print in a normal terminal
try:
    display
except NameError:
    display = print

_chart_names = iter(["1_messages_per_language", "2_algorithm_accuracy",
                     "3_confusion_matrix", "4_routing_per_team"])


def save_chart():
    """Save the current chart into outputs/charts (and show it if --show-charts)."""
    path = CHARTS_DIR / (next(_chart_names) + ".png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("Chart saved:", path.relative_to(PROJECT_ROOT))
    if ARGS.show_charts:
        save_chart()
    plt.close("all")

# Data handling and charts
import pandas as pd
import matplotlib.pyplot as plt

# NLP library
import nltk
from nltk.tokenize import wordpunct_tokenize   # splits text into words (works for Urdu too)
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Machine learning
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

RANDOM_SEED = 42           # same seed = same results every time the notebook runs
MESSAGES_PER_LANGUAGE = 1500

# Download the NLTK resources we need (stopword lists and WordNet for lemmatization)
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

print("Libraries loaded.")


# ## Step 1: Dataset collection
# No single public dataset has English, Urdu and Roman Urdu together, so we combine four public sources:
# 
# | Language | Source | Original size |
# |---|---|---|
# | Roman Urdu | UCI Machine Learning Repository: *Roman Urdu Data Set* (Sharf, 2018) | 20,229 comments |
# | Urdu (اردو) | Hugging Face: *DGurgurov/urdu_sa* (Urdu Sentiment Corpus, Khan et al.) | 1,811 reviews |
# | English | Kaggle: *Language Detection* (basilb2s), English rows | 1,385 sentences |
# | English (casual) | UCI *SMS Spam Collection*, normal ("ham") messages only | 4,825 messages |
# 
# The SMS messages are added so that English also contains short, informal, chat-like text,
# just like real customer messages. Long Urdu reviews are split into single sentences.
# We keep **1,500 messages per language** so the classes are balanced.

# In[2]:


DATA_DIR = str(PROJECT_ROOT / "data")
os.makedirs(DATA_DIR, exist_ok=True)
FINAL_DATASET = os.path.join(DATA_DIR, "language_dataset.csv")

# Where each raw file is downloaded from
SOURCES = {
    "roman_urdu.zip":        "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip",
    "urdu_reviews.csv":      "https://huggingface.co/datasets/DGurgurov/urdu_sa/resolve/main/dev.csv",
    "english_sentences.csv": "https://huggingface.co/datasets/FrancophonIA/language_detection/resolve/main/train.csv",
    "english_sms.tsv":       "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
}


def download_file(file_name, url):
    """Download one raw file into the data folder (skipped if it is already there)."""
    path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(path):
        print("Downloading", file_name, "...")
        urllib.request.urlretrieve(url, path)
    return path


def urdu_ratio(text):
    """Share of characters in a text that are Urdu/Arabic script letters."""
    return len(re.findall(r"[\u0600-\u06FF]", text)) / max(len(text), 1)


def good_length(text, low=10, high=200):
    """Keep messages that are about the size of a real customer message."""
    return low <= len(text) <= high


def load_roman_urdu():
    zip_path = download_file("roman_urdu.zip", SOURCES["roman_urdu.zip"])
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("Roman Urdu DataSet.csv") as f:
            df = pd.read_csv(f, header=None, on_bad_lines="skip")
    texts = df[0].dropna().astype(str).str.strip()
    # keep Latin-script comments only (no Urdu letters)
    return [t for t in texts if good_length(t) and urdu_ratio(t) == 0]


def load_urdu():
    df = pd.read_csv(download_file("urdu_reviews.csv", SOURCES["urdu_reviews.csv"]))
    sentences = []
    for review in df["text"].dropna().astype(str):
        # split long reviews into sentences at Urdu/English sentence marks
        for sentence in re.split(r"[۔؟!?\n]+", review):
            sentence = sentence.strip(" .،,\"'")
            if good_length(sentence, 15, 200) and urdu_ratio(sentence) > 0.6:
                sentences.append(sentence)
    return sentences


def load_english():
    wiki = pd.read_csv(download_file("english_sentences.csv", SOURCES["english_sentences.csv"]))
    wiki = wiki.loc[wiki["Language"] == "English", "Text"].astype(str).str.strip()
    sms = pd.read_csv(download_file("english_sms.tsv", SOURCES["english_sms.tsv"]),
                      sep="\t", header=None, names=["label", "message"])
    sms = sms.loc[sms["label"] == "ham", "message"].astype(str).map(html.unescape).str.strip()
    half = MESSAGES_PER_LANGUAGE // 2
    wiki = pd.Series([t for t in wiki if good_length(t)]).drop_duplicates()
    sms = pd.Series([t for t in sms if good_length(t)]).drop_duplicates()
    return (list(wiki.sample(half, random_state=RANDOM_SEED)) +
            list(sms.sample(MESSAGES_PER_LANGUAGE - half, random_state=RANDOM_SEED)))


def build_dataset():
    """Download all sources and combine them into one balanced CSV file."""
    parts = {"Roman Urdu": load_roman_urdu(), "Urdu": load_urdu(), "English": load_english()}
    frames = []
    for language, texts in parts.items():
        frame = pd.DataFrame({"text": texts, "language": language}).drop_duplicates("text")
        frames.append(frame.sample(MESSAGES_PER_LANGUAGE, random_state=RANDOM_SEED))
    data = pd.concat(frames).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    data.to_csv(FINAL_DATASET, index=False, encoding="utf-8")
    return data


# Use the ready CSV if it is already uploaded, otherwise download and build it
if os.path.exists(FINAL_DATASET):
    dataset = pd.read_csv(FINAL_DATASET)
    print("Loaded existing dataset file.")
else:
    dataset = build_dataset()
    print("Dataset downloaded and saved to", FINAL_DATASET)

print("Total messages:", len(dataset))


# ## Step 2: Explore the dataset
# How many messages each language has, how long they are, and a few examples.

# In[3]:


print(dataset["language"].value_counts(), "\n")

dataset["length"] = dataset["text"].str.len()
print("Average message length (characters):")
print(dataset.groupby("language")["length"].mean().round(1), "\n")

# Two example messages from each language
pd.set_option("display.max_colwidth", 100)
display(dataset.groupby("language").head(2)[["language", "text"]].sort_values("language"))


# In[4]:


# Bar chart: number of messages per language
colors = ["#4C72B0", "#55A868", "#C44E52"]
dataset["language"].value_counts().plot(kind="bar", color=colors, figsize=(6, 4))
plt.title("Messages per language")
plt.ylabel("Number of messages")
plt.xticks(rotation=0)
plt.tight_layout()
save_chart()


# ## Step 3: Text preprocessing
# Core NLP preprocessing steps applied to every message:
# 
# 1. **Cleaning:** lowercase, remove links, numbers and punctuation (English and Urdu punctuation like ۔ ، ؟)
# 2. **Tokenization:** split the text into words
# 3. **Stopword removal:** remove very common words. NLTK gives the English list; NLTK has no Urdu or
#    Roman Urdu list, so we wrote our own small lists
# 4. **Stemming** (Porter Stemmer) and **Lemmatization** (WordNet): reduce English words to their root.
#    These tools only support English, so they are applied to English messages only

# In[5]:


from nltk.corpus import stopwords

ENGLISH_STOPWORDS = set(stopwords.words("english"))

# Our own stopword lists (NLTK does not have Urdu or Roman Urdu)
URDU_STOPWORDS = {
    "کا", "کی", "کے", "ہے", "ہیں", "میں", "سے", "کو", "نے", "اور", "یہ", "وہ", "تو", "بھی",
    "پر", "ایک", "اس", "تک", "کیا", "تھا", "تھی", "تھے", "ہو", "کر", "جو", "کہ", "ہی", "گا", "گی", "رہا", "رہی", "لیے",
}
ROMAN_URDU_STOPWORDS = {
    "ka", "ki", "ke", "hai", "hain", "mein", "main", "se", "ko", "ne", "aur", "ye", "yeh", "wo", "woh",
    "to", "bhi", "par", "pe", "ek", "is", "us", "tha", "thi", "the", "ho", "kar", "jo", "keh", "k",
    "hi", "ga", "gi", "raha", "rahi", "liye", "h", "na", "nahi", "kya",
}
STOPWORDS_BY_LANGUAGE = {"English": ENGLISH_STOPWORDS, "Urdu": URDU_STOPWORDS,
                         "Roman Urdu": ROMAN_URDU_STOPWORDS}

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Step 1: lowercase and remove links, numbers and punctuation."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # links
    text = re.sub(r"[0-9۰-۹]+", " ", text)               # English and Urdu digits
    text = re.sub(r"[^\w\s]|_", " ", text)               # punctuation (keeps Urdu letters)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    """Step 2: split the cleaned text into a list of words."""
    return wordpunct_tokenize(text)


def remove_stopwords(tokens, language):
    """Step 3: drop the common words of that language."""
    return [word for word in tokens if word not in STOPWORDS_BY_LANGUAGE[language]]


def stem_and_lemmatize(tokens):
    """Step 4: root forms for English words (e.g. 'delivered' -> 'deliv', 'orders' -> 'order')."""
    stems = [stemmer.stem(word) for word in tokens]
    lemmas = [lemmatizer.lemmatize(word) for word in tokens]
    return stems, lemmas


dataset["clean_text"] = dataset["text"].apply(clean_text)
print("Cleaning applied to all", len(dataset), "messages.")


# In[6]:


# Show every preprocessing step on one example from each language
examples = {
    "English": "My order #4521 was delivered to the WRONG address!! Please help.",
    "Urdu": "میرا آرڈر ابھی تک نہیں پہنچا ہے، براہ کرم بتائیں کہ مسئلہ کیا ہے۔",
    "Roman Urdu": "Mera order 3 din se nahi aya, kya masla hai???",
}

for language, message in examples.items():
    cleaned = clean_text(message)
    tokens = tokenize(cleaned)
    without_stopwords = remove_stopwords(tokens, language)
    print(f"===== {language} =====")
    print("Original         :", message)
    print("Cleaned          :", cleaned)
    print("Tokens           :", tokens)
    print("No stopwords     :", without_stopwords)
    if language == "English":
        stems, lemmas = stem_and_lemmatize(without_stopwords)
        print("Stemmed          :", stems)
        print("Lemmatized       :", lemmas)
    print()


# ## Step 4: Feature extraction (TF-IDF on character n-grams)
# A machine learning model needs numbers, not text. We use **TF-IDF** on **character n-grams**
# (pieces of 1 to 3 letters, e.g. `"hai"` → `h`, `ha`, `hai`, `ai`, `i`).
# 
# Why characters and not whole words? Each language has its own letter patterns:
# Roman Urdu has pieces like `aa`, `kh`, `hai`; English has `th`, `ing`, `the`; Urdu uses a different alphabet.
# These patterns still work for words the model has never seen and for spelling mistakes
# ("nahi", "nai", "nhi"), which are very common in Roman Urdu.
# 
# **Note on stopwords:** for *detecting the language* we keep the stopwords, because words like
# `hai`, `ka`, `the`, `is` are the strongest clues of which language a message is in.
# Step 7 proves this with an experiment. Stopword removal is still used in Step 8 to pull out the keywords for the agent.
# 
# The data is split **80% for training** and **20% for testing**.

# In[7]:


X_train, X_test, y_train, y_test = train_test_split(
    dataset["clean_text"], dataset["language"],
    test_size=0.2, random_state=RANDOM_SEED, stratify=dataset["language"])

vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2)
X_train_vectors = vectorizer.fit_transform(X_train)   # learn the n-grams from training data only
X_test_vectors = vectorizer.transform(X_test)

print("Training messages:", X_train_vectors.shape[0])
print("Testing messages :", X_test_vectors.shape[0])
print("Number of features (character n-grams):", X_train_vectors.shape[1])


# ## Step 5: Train the classifier (Naive Bayes) and compare algorithms
# Our main model is **Multinomial Naive Bayes**: simple, fast and well suited to text.
# For comparison we also train **Logistic Regression** and **Support Vector Machine (SVM)**.

# In[8]:


models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(),
}

results = {}
for name, model in models.items():
    model.fit(X_train_vectors, y_train)
    predictions = model.predict(X_test_vectors)
    results[name] = accuracy_score(y_test, predictions) * 100
    print(f"{name:20s} accuracy: {results[name]:.2f}%")

# Chart comparing the three algorithms
plt.figure(figsize=(6, 4))
bars = plt.bar(results.keys(), results.values(), color=["#4C72B0", "#55A868", "#C44E52"])
plt.bar_label(bars, fmt="%.2f%%")
plt.ylim(min(results.values()) - 5, 100)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy of each algorithm on the test set")
plt.tight_layout()
save_chart()

# Naive Bayes is the model used by the router
classifier = models["Naive Bayes"]


# ## Step 6: Evaluate the Naive Bayes model
# * **Classification report:** precision, recall and F1-score for each language
# * **Confusion matrix:** which languages get mixed up with each other
# * **Wrong predictions:** real examples where the model made a mistake
# 
# Look closely at the wrong predictions: many of them are comments from the Roman Urdu dataset that are
# actually written in **English** (e.g. "perfect diet suggestions for me"). In those cases the model is right
# and the dataset label is wrong, so the real accuracy is even a little higher than the number shown.

# In[9]:


nb_predictions = classifier.predict(X_test_vectors)
print(classification_report(y_test, nb_predictions, digits=3))

ConfusionMatrixDisplay.from_predictions(y_test, nb_predictions, cmap="Blues")
plt.title("Confusion matrix: Naive Bayes")
plt.tight_layout()
save_chart()


# In[10]:


# Messages the model got wrong (useful for the Results and Limitations slides)
test_results = pd.DataFrame({"message": X_test, "actual": y_test, "predicted": nb_predictions})
mistakes = test_results[test_results["actual"] != test_results["predicted"]]
print(f"Wrong predictions: {len(mistakes)} out of {len(test_results)}")
display(mistakes.head(10))


# ## Step 7: Experiment: does stopword removal help language detection?
# We train the same Naive Bayes model again, this time on text **with stopwords removed**, and compare.

# In[11]:


def text_without_stopwords(row):
    return " ".join(remove_stopwords(tokenize(row["clean_text"]), row["language"]))

no_stop_text = dataset.apply(text_without_stopwords, axis=1)
Xs_train, Xs_test, ys_train, ys_test = train_test_split(
    no_stop_text, dataset["language"], test_size=0.2,
    random_state=RANDOM_SEED, stratify=dataset["language"])

stop_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2)
stop_model = MultinomialNB().fit(stop_vectorizer.fit_transform(Xs_train), ys_train)
accuracy_without_stopwords = accuracy_score(ys_test, stop_model.predict(stop_vectorizer.transform(Xs_test))) * 100

print(f"Naive Bayes WITH stopwords   : {results['Naive Bayes']:.2f}%")
print(f"Naive Bayes WITHOUT stopwords: {accuracy_without_stopwords:.2f}%")


# ## Step 8: The Language Router (final system)
# For each customer message the system:
# 1. Cleans the message
# 2. Predicts the language with Naive Bayes, with a confidence score
# 3. Picks the support team for that language
# 4. Removes stopwords to show the agent the **keywords** of the message

# In[12]:


SUPPORT_TEAMS = {
    "English": "English Support Team",
    "Urdu": "Urdu Support Team",
    "Roman Urdu": "Roman Urdu Support Team",
}


def route_message(message):
    """Detect the language of a customer message and decide which team gets it."""
    cleaned = clean_text(message)
    if not cleaned:
        return {"message": message, "language": "Unknown", "confidence": "-",
                "route_to": "General Support Team", "keywords": ""}

    vector = vectorizer.transform([cleaned])
    language = classifier.predict(vector)[0]
    confidence = classifier.predict_proba(vector).max() * 100
    keywords = remove_stopwords(tokenize(cleaned), language)

    return {"message": message, "language": language, "confidence": f"{confidence:.1f}%",
            "route_to": SUPPORT_TEAMS[language], "keywords": ", ".join(keywords)}


# New customer messages that are NOT in the dataset
customer_messages = [
    "My debit card is blocked, I cannot withdraw money.",
    "I want to change the delivery address of my order.",
    "Please refund my payment, the product was damaged.",
    "میرا اکاؤنٹ بند ہو گیا ہے، مدد کریں",
    "مجھے اپنے آرڈر کی واپسی کرنی ہے",
    "انٹرنیٹ پیکج کام نہیں کر رہا",
    "mera order abhi tak deliver nahi hua",
    "bhai mera balance kat gaya hai bina wajah",
    "app open nahi ho rahi kal se, kya masla hai",
]

routing_table = pd.DataFrame([route_message(m) for m in customer_messages])
display(routing_table)


# In[13]:


# Messages routed to each team (chart for the Results slide)
routing_table["route_to"].value_counts().plot(kind="barh", color="#4C72B0", figsize=(6, 3))
plt.title("Messages routed to each support team")
plt.xlabel("Number of messages")
plt.tight_layout()
save_chart()


# ## Step 9: Try it yourself
# Run the cell below and type any message. Type **exit** to stop.

# In[14]:


def interactive_router():
    print("Type a customer message (or 'exit' to stop)")
    while True:
        message = input("\nCustomer message: ")
        if message.strip().lower() == "exit":
            print("Router stopped.")
            break
        result = route_message(message)
        print(f"Language : {result['language']}  (confidence {result['confidence']})")
        print(f"Route to : {result['route_to']}")
        print(f"Keywords : {result['keywords']}")


if ARGS.no_interactive or not sys.stdin.isatty():
    print("Interactive test skipped.")
else:
    interactive_router()


# ## Step 10: Export the model for the web frontend
# The project also has a web frontend (`Language_Router_App.html`) where anyone can type a message and see the
# language, confidence, support team and keywords, plus a live support inbox.
# This cell saves the trained TF-IDF vocabulary and Naive Bayes weights to `model.json`, which the website uses.
# The website repeats the same steps in JavaScript, and gives the same answer as this notebook for all 900 test messages.

# In[15]:


import json

ngrams = sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get)   # features in index order
model_export = {
    "classes": [str(c) for c in classifier.classes_],
    "ngrams": ngrams,
    "idf": [round(float(x), 6) for x in vectorizer.idf_],
    "logPrior": [float(x) for x in classifier.class_log_prior_],
    "logProb": [[round(float(x), 6) for x in row] for row in classifier.feature_log_prob_],
    "stopwords": {lang: sorted(words) for lang, words in STOPWORDS_BY_LANGUAGE.items()},
    "teams": SUPPORT_TEAMS,
    "metrics": {"accuracy": round(results["Naive Bayes"], 2), "test": len(y_test),
                "train": len(y_train), "features": len(ngrams)},
}
with open(MODEL_PATH, "w", encoding="utf-8") as f:
    json.dump(model_export, f, ensure_ascii=False, separators=(",", ":"))

print("Saved", MODEL_PATH.relative_to(PROJECT_ROOT), "with", len(ngrams), "features")

# Put the freshly trained model inside the web page so it keeps working offline
from update_frontend import embed_model
embed_model(MODEL_PATH, FRONTEND_PATH)


# ## Conclusion
# * The system detects **English, Urdu and Roman Urdu** customer messages and routes each one to the right support team.
# * The core NLP steps were used: cleaning, tokenization, stopword removal, stemming, lemmatization,
#   TF-IDF feature extraction and a Naive Bayes classifier.
# * Naive Bayes was compared with Logistic Regression and SVM; accuracies are shown in Step 5.
# * A web frontend lets anyone try the router in the browser and see messages land in a support inbox (Step 10).
# 
# ## Limitations
# * Very short messages ("ok", "thanks", "hello") are hard to classify because they are used in every language.
# * Messages that mix English and Roman Urdu equally can go either way.
# * The Roman Urdu data comes from public comments and may contain a few English-only comments, which adds some noise.
# 
# ## Future work
# * Add more languages (Sindhi, Punjabi, Pashto).
# * Detect the *topic* of the message too (billing, delivery, account) to route it to the exact department.
# * Put the web frontend online and connect it to a WhatsApp chatbot.
# 
# ## References
# 1. Sharf, Z. (2018). *Roman Urdu Data Set.* UCI Machine Learning Repository. https://doi.org/10.24432/C58325
# 2. Khan, M. Y., & Nizami, M. S. (2020). *Urdu Sentiment Corpus (v1.0).* ICISCT 2020. Data via Hugging Face: https://huggingface.co/datasets/DGurgurov/urdu_sa
# 3. Basil, B. *Language Detection dataset.* Kaggle. https://www.kaggle.com/datasets/basilb2s/language-detection
# 4. Almeida, T. A., & Hidalgo, J. M. G. (2011). *SMS Spam Collection.* UCI Machine Learning Repository.
# 5. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python* (NLTK). O'Reilly.
# 6. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
