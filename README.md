# Smart Customer Support Language Router

<div align="center">

**An AI-powered language router that understands English, Urdu, and Roman Urdu**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF-FF6F00?style=for-the-badge)](#how-it-works)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/Project-Academic-blueviolet?style=for-the-badge)](#)

**Natural Language Processing Course Project**  
**Instructor:** Ma'am Mahnoor

<br>

**[▶ Watch the Project Presentation](./docs/Language_Router_Presentation_Video.mp4)** ·
**[View the Slides](./docs/Language_Router_Presentation.pptx)** ·
**[Try the Web App](./frontend/index.html)**

</div>

---

## Why this project?

Customer support teams often receive messages in three different forms:

| Customer message | Detected language | Routed team |
|---|---|---|
| `My order has not arrived yet.` | English | English Support |
| `میرے آرڈر میں ابھی تک نہیں پہنچا۔` | Urdu | Urdu Support |
| `mera order nahi aya` | Roman Urdu | Roman Urdu Support |

The Language Router reads the message, identifies the language, and sends it to the correct support team automatically—helping teams respond faster and organize conversations more efficiently.

---

## Project demo

<div align="center">

[![Watch the Language Router presentation](./outputs/charts/2_algorithm_accuracy.png)](./docs/Language_Router_Presentation_Video.mp4)

**[▶ Play the presentation video](./docs/Language_Router_Presentation_Video.mp4)**

</div>

### Try it in the browser

The web app runs the trained model directly in the browser, with no Python server required.

1. Open `frontend/index.html`.
2. Enter a customer message.
3. Select **Route to Team**.
4. View the detected language, confidence, routing result, and important keywords.

> Examples:
> - `I need help with my bill`
> - `میرا نوٹیفکیشن نہیں آرہا`
> - `mera password reset kar dein`

---

## Features

- Detects **English**, **Urdu**, and **Roman Urdu**
- Routes each message to the matching support team
- Uses TF-IDF character features for robust script and spelling detection
- Compares Naive Bayes, Logistic Regression, and Linear SVM
- Provides confidence scores and keyword explanations
- Includes a fully interactive, offline browser demo
- Generates charts and an exportable model automatically
- Includes a Jupyter notebook for step-by-step presentation

---

## How it works

```text
Customer message
      │
      ▼
Text cleaning
      │
      ▼
Tokenization + Stopword removal
      │
      ▼
Stemming / Lemmatization
      │
      ▼
Character TF-IDF (1–3 grams)
      │
      ▼
Naive Bayes language classifier
      │
      ▼
Language + Confidence + Support Team
```

The system uses **character n-grams** because they are effective for both Urdu script and Roman Urdu spellings. For example, small character patterns remain useful even when customers vary their spelling or use informal wording.

---

## Results

Evaluation was performed on a test set of **900 messages**, using an **80/20 split** and random seed **42**.

| Algorithm | Test Accuracy |
|---|---:|
| **Naive Bayes — main model** | **98.44%** |
| Linear SVM | 97.89% |
| Logistic Regression | 97.78% |

### Stopword experiment

| Configuration | Accuracy |
|---|---:|
| Naive Bayes with stopwords | **98.44%** |
| Naive Bayes without stopwords | 97.44% |

For this project, retaining stopwords produced the best result.

<div align="center">

<img src="./outputs/charts/1_messages_per_language.png" alt="Messages per language" width="48%">
<img src="./outputs/charts/2_algorithm_accuracy.png" alt="Algorithm accuracy" width="48%">

<img src="./outputs/charts/3_confusion_matrix.png" alt="Confusion matrix" width="48%">
<img src="./outputs/charts/4_routing_per_team.png" alt="Routing per team" width="48%">

</div>

---

## Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| Data processing | pandas |
| NLP | NLTK |
| Feature extraction | TF-IDF |
| Machine learning | scikit-learn |
| Visualization | Matplotlib |
| Notebook | Jupyter |
| Web interface | HTML, CSS, JavaScript |

---

## Project structure

```text
LanguageRouter/
├── data/
│   └── language_dataset.csv       # 4,500 balanced messages
├── docs/
│   ├── Language_Router_Presentation.pptx
│   └── Language_Router_Presentation_Video.mp4
├── frontend/
│   ├── index.html                 # Browser demo
│   ├── css/
│   └── js/
├── notebooks/
│   └── Language_Router_NLP_Project.ipynb
├── outputs/
│   ├── model.json                 # Exported trained model
│   └── charts/                    # Result visualizations
├── src/
│   ├── language_router.py         # Training and evaluation pipeline
│   └── update_frontend.py         # Updates the browser model
├── requirements.txt
├── setup.sh
├── run_project.sh
└── README.md
```

---

## Quick start

### Option 1 — Launch the web app

Open [frontend/index.html](./frontend/index.html) in Chrome, Edge, or Firefox.

No Python installation or server setup is required for the browser demo.

### Option 2 — Run the complete Python project

**macOS / Linux**

```bash
chmod +x *.sh
./setup.sh
./run_project.sh
```

**Windows**

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\language_router.py
```

To keep the program from opening chart windows:

```bash
python src/language_router.py --no-interactive
```

### Option 3 — Explore the notebook

```bash
jupyter notebook notebooks/Language_Router_NLP_Project.ipynb
```

You can also upload the notebook to [Google Colab](https://colab.research.google.com), place `language_dataset.csv` in a `data` folder, and run all cells.

---

## Pipeline commands

| Command | What it does |
|---|---|
| `./setup.sh` | Creates the environment and installs dependencies |
| `./run_project.sh` | Trains, evaluates, and exports the model |
| `python src/language_router.py --show-charts` | Shows charts in open windows |
| `python src/language_router.py --no-interactive` | Runs without the final typing prompt |
| `jupyter notebook` | Opens the interactive notebook |

---

## Dataset

The project combines public sources to create a balanced dataset of **1,500 messages per language**:

1. **Roman Urdu:** UCI Roman Urdu Data Set — Sharf (2018)
2. **Urdu:** Urdu Sentiment Corpus — Hugging Face `DGurgurov/urdu_sa`
3. **English:** Language Detection Dataset — Kaggle `basilb2s/language-detection`
4. **English conversational text:** UCI SMS Spam Collection — normal `"ham"` messages

The final dataset contains **4,500 unique messages**.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `python` is not recognized | Install Python 3.10+ and enable **Add Python to PATH** |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| NLTK download fails | Check the internet connection and rerun setup |
| Dataset is missing | Restore `data/language_dataset.csv` or run the Python pipeline to download and build it |
| Web app says the model could not load | Run `python src/update_frontend.py` or restore `frontend/index.html` |
| Jupyter is unavailable | Install Jupyter with `pip install notebook ipykernel` |

---

## Presentation materials

- [**Watch the project presentation video**](./docs/Language_Router_Presentation_Video.mp4)
- [**Download the PowerPoint presentation**](./docs/Language_Router_Presentation.pptx)

---

<div align="center">

### Built for smarter customer support

**English · Urdu · Roman Urdu → The right support team**

Made as a Natural Language Processing course project.

</div>
