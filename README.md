# Smart Customer Support Language Router

**Course:** Natural Language Processing | **Instructor:** Ma'am Mahnoor
**Project topic:** Language Detection (English vs Urdu)

An NLP system that detects the language of a customer message (**English**, **Urdu** or **Roman Urdu**)
and routes it to the support team that speaks that language. It has a Python training pipeline, a Jupyter
notebook, and a web app that runs the same trained model in the browser.

---

## Project structure

```
LanguageRouter/
│
├── README.md                  ← this file
├── requirements.txt           ← Python libraries
│
├── 1_setup.bat                ← Windows: one-time setup (double-click)
├── 2_run_project.bat          ← Windows: train + evaluate + test the router
├── 3_open_web_app.bat         ← Windows: open the web app
├── 4_start_notebook.bat       ← Windows: open the notebook in Jupyter
├── setup.sh / run_project.sh / open_web_app.sh / start_notebook.sh   ← same for Mac/Linux
│
├── data/
│   └── language_dataset.csv   ← 4,500 messages (1,500 per language): columns text, language
│
├── src/
│   ├── language_router.py     ← full pipeline: preprocessing → TF-IDF → Naive Bayes → router
│   └── update_frontend.py     ← copies the trained model into the web app
│
├── notebooks/
│   └── Language_Router_NLP_Project.ipynb   ← same project, step by step (Jupyter / Colab)
│
├── frontend/
│   └── index.html             ← web app (works offline, model built in)
│
├── outputs/
│   ├── model.json             ← exported model (TF-IDF vocabulary + Naive Bayes weights)
│   └── charts/                ← the 4 result charts (PNG), regenerated on every run
│
└── docs/
    ├── Language_Router_Presentation.pptx
    └── Language_Router_Presentation_Video.mp4
```

### How the parts connect

```
data/language_dataset.csv
        │
        ▼
src/language_router.py  ──►  outputs/charts/*.png
        │
        ├──►  outputs/model.json
        │
        └──►  frontend/index.html   (model copied in by update_frontend.py)
```

---

## Setup (do this once)

### Step 1: Install Python
Download **Python 3.10 or newer** from https://www.python.org/downloads/

- **Windows:** on the first installer screen tick **"Add Python to PATH"**, then click *Install Now*.
- Check it: open Command Prompt and type `python --version`.

### Step 2: Unzip the project
Unzip `LanguageRouter.zip` somewhere simple, e.g. `C:\Projects\LanguageRouter` or your Desktop.

### Step 3: Run the setup script
- **Windows:** double-click **`1_setup.bat`**
- **Mac/Linux:** open a terminal in the folder and run `chmod +x *.sh && ./setup.sh`

This creates a virtual environment (`venv/`), installs all libraries from `requirements.txt` and downloads
the NLTK data (stopwords, WordNet). You need internet for this step only. It takes 2–5 minutes.

<details>
<summary>Manual setup (if you prefer typing the commands)</summary>

```bash
cd LanguageRouter
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```
</details>

---

## Running the project

### A) Web app: no Python needed
Double-click **`3_open_web_app.bat`** (or open `frontend/index.html` in Chrome/Edge/Firefox).
Type a message such as `mera order nahi aya` or tap an example, then press **Route to team**. You'll see:
the language, a confidence ring, the support team, the keywords, and each step the model took.

### B) Full Python pipeline
Double-click **`2_run_project.bat`** (Mac/Linux: `./run_project.sh`). It:

1. Loads `data/language_dataset.csv`
2. Shows dataset statistics and the preprocessing steps (cleaning, tokenization, stopwords, stemming, lemmatization)
3. Trains Naive Bayes, Logistic Regression and SVM and prints their accuracy
4. Prints the classification report and the wrong predictions
5. Runs the stopword experiment
6. Routes 9 new customer messages
7. Saves the 4 charts to `outputs/charts/`, the model to `outputs/model.json`, and updates the web app
8. Asks you to type your own messages: `Customer message:`. Type `exit` to stop.

Options (add after the command, e.g. `python src/language_router.py --show-charts`):

| Option | What it does |
|---|---|
| `--show-charts` | Also open each chart in a window (close it to continue) |
| `--no-interactive` | Skip the "type a message" test at the end |

### C) Jupyter notebook (best for presentation)
Double-click **`4_start_notebook.bat`** (Mac/Linux: `./start_notebook.sh`). In the browser tab that opens,
click **Run → Run All Cells**. Charts and tables appear inside the notebook.
In Step 9, type messages to test the router, then type `exit` so the remaining cells can run.

**Google Colab:** upload the notebook to https://colab.research.google.com, create a folder `data`
in the Files panel, upload `language_dataset.csv` into it, then *Runtime → Run all*.

---

## Pipeline

Input message → Cleaning → Tokenization → Stopword removal → Stemming / Lemmatization (English)
→ TF-IDF character n-grams (1–3) → Naive Bayes → Language + support team + keywords

## Results (test set of 900 messages, 80/20 split, seed 42)

| Algorithm | Accuracy |
|---|---|
| **Naive Bayes (main model)** | **98.44%** |
| Support Vector Machine | 97.89% |
| Logistic Regression | 97.78% |

Experiment: Naive Bayes **with** stopwords 98.44% vs **without** stopwords 97.44%. Stopwords help language detection.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python with **Add Python to PATH** ticked, then run `1_setup.bat` again |
| `Please run 1_setup.bat first` | Setup hasn't been done yet, or the `venv` folder was deleted |
| `ModuleNotFoundError` | Run `1_setup.bat` again |
| It starts "Downloading roman_urdu.zip…" | `data/language_dataset.csv` is missing. Put it back in `data/` |
| NLTK / SSL download error | Check your internet and run again (only needed once) |
| Web app says "Model could not load" | Restore `frontend/index.html` from the zip, or run `python src/update_frontend.py` |
| Windows blocks the .bat file | Click *More info → Run anyway* (SmartScreen warning for downloaded scripts) |

---

## Datasets used
1. Roman Urdu Data Set: UCI Machine Learning Repository (Sharf, 2018)
2. Urdu Sentiment Corpus: Hugging Face `DGurgurov/urdu_sa` (Khan & Nizami, 2020)
3. Language Detection dataset: Kaggle `basilb2s/language-detection` (English rows)
4. SMS Spam Collection: UCI (normal "ham" messages only)

## Libraries
pandas, NLTK, scikit-learn, matplotlib, Jupyter
