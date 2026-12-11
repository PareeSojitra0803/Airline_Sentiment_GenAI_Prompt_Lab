# ✈️ Airline Sentiment Analysis — GenAI Prompt Lab

> Generative AI Practical Report 1 — Red & White Skill Education

A Gemini-powered Prompt Lab that studies prompt engineering and generation parameters through airline tweet sentiment classification. The project evaluates how different prompting strategies affect classification quality, output validity, token usage and response time, then connects the experiments to a Streamlit application with a human-feedback loop.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Objectives](#-objectives)
- [Dataset](#-dataset)
- [Workflow](#-workflow)
- [Prompting Experiments](#-prompting-experiments)
- [Parameter Experiments](#-parameter-experiments)
- [Streamlit Application](#-streamlit-application)
- [Tools and Technologies](#-tools-and-technologies)
- [Repository Structure](#-repository-structure)
- [Installation and Usage](#-installation-and-usage)
- [Results](#-results)
- [Project Scope](#-project-scope)
- [AI Use Declaration](#-ai-use-declaration)
- [Project Explanation Video](#-project-explanation-video)
- [Author](#-author)

---

## 📌 Project Overview

Airline tweets contain customer opinions about flight delays, staff behaviour, baggage, bookings and overall travel experience. This project uses Gemini to classify each tweet as **positive**, **neutral** or **negative**.

The main focus is not only classification. It is a practical comparison of prompt-engineering techniques and model-generation settings. A held-out sample of 30 tweets is used for the prompting study. Since each tweet represents 1/30 of the evaluation sample (approximately 3.3 percentage points), small score differences should be treated cautiously.

## 🎯 Objectives

- Understand AI, ML, DL, GenAI, BI, AGI and Agentic AI.
- Explore Gemini model families and Google AI Studio.
- Compare zero-shot, one-shot, few-shot, role-based JSON and reasoning-oriented prompts.
- Measure accuracy, macro-F1, invalid-output rate, token usage and latency.
- Experiment with temperature, Top-P, Top-K, repeatability and output controls.
- Compare current AI assistants and complete the required tool mini-labs.
- Build a four-tab Streamlit Prompt Lab with a feedback dashboard.
- Improve one prompt using collected human feedback.

## 📂 Dataset

**Twitter US Airline Sentiment** (Crowdflower/Kaggle)

| Item | Details |
|---|---|
| Source | Kaggle — Twitter US Airline Sentiment |
| Expected file | `data/Tweets.csv` |
| Text column | `text` |
| Target column | `airline_sentiment` |
| Classes | positive, neutral, negative |
| Evaluation sample | 30 tweets — 10 per class |
| Sampling | `random_state=42` |

The 30 evaluation tweets are held out. Few-shot examples must come from the remaining dataset, not from the evaluation sample.

## 🔄 Workflow

1. Configure a Python virtual environment and protect the Gemini API key.
2. Connect to Gemini using the Google GenAI SDK.
3. Inspect the airline sentiment dataset and create the fixed 30-tweet evaluation sample.
4. Compare five prompting approaches on the same held-out tweets.
5. Sweep generation parameters and test repeatability.
6. Explore Gemini, AI Studio and the other AI tools listed in the practical.
7. Build the Streamlit app and collect feedback.
8. Export the notebook, capture screenshots and prepare the demonstration video.

## 🧪 Prompting Experiments

The notebook evaluates:
- Zero-shot prompting
- One-shot prompting
- Few-shot prompting (6 examples)
- Role-based prompting with JSON output
- Reasoning-oriented prompting with a concise, user-facing explanation (not hidden chain-of-thought)

Metrics: accuracy, macro-F1, invalid output percentage, token usage and latency. Example order is also tested. The notebook produces an error analysis and a before/after prompt comparison.

## 🎛️ Parameter Experiments

Temperature, Top-P and Top-K are tested through controlled runs. The practical also asks for output diversity, Jaccard similarity, repeated classification consistency, seed/determinism behaviour, maximum output tokens, stop sequences and a settings guide.

Model support changes over time. Any rejected parameter is recorded with the actual API error rather than silently removed.

## 🖥️ Streamlit Application

| Tab | Purpose |
|---|---|
| Playground | Prompt techniques, parameter controls, latency and token information |
| Tweet Classifier | Sentiment prediction with prompt inspection |
| Feedback Dashboard | Ratings, positive rate by technique and CSV download |
| About | Project details and methodology |

The feedback loop requires at least 15 ratings, including 2 classmates, followed by revision of the lowest-rated prompt.

## 🛠️ Tools and Technologies

| Category | Tools |
|---|---|
| Language | Python |
| LLM | Gemini API |
| SDK | Google GenAI |
| Application | Streamlit |
| Data handling | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Evaluation | Scikit-learn |
| Environment | VS Code, venv, Jupyter |
| Version control | Git and GitHub |

## 📁 Repository Structure

```text
Airline_Sentiment_GenAI_Prompt_Lab/
│
├── README.md
├── GenAI_PR1.ipynb
├── app.py
├── llm_utils.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
│
├── data/
│   └── README.md
│
├── results/
│   └── .gitkeep
│
├── plots/
│   └── .gitkeep
│
├── screenshots/
│   └── .gitkeep
│
└── exports/
    └── .gitkeep
```

Generated CSVs, plots, screenshots and notebook exports are added to their respective folders as the practical is completed. The explanation video is prepared separately and linked below.

## 🚀 Installation and Usage

### 1. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Gemini

Open `.env` and add:
- Your Gemini API key from https://aistudio.google.com/apikey
- A currently available Flash / Flash-Lite model ID

Check the exact model ID on the day you begin. Do not assume an old model name is still available.

### 4. Add the dataset

Place the original Kaggle CSV at `data/Tweets.csv`.

### 5. Run the notebook

Open `GenAI_PR1.ipynb` in VS Code and select the `.venv` Python kernel. Run the cells from top to bottom.

### 6. Run the application

```bash
streamlit run app.py
```

## 📊 Results

Results will be added after the experiments have actually been executed. No accuracy, F1-score, latency or model winner is claimed in advance.

| Experiment | Output |
|---|---|
| Prompt comparison | `results/prompt_comparison.csv` |
| Example-order test | `results/example_order.csv` |
| Parameter sweep | `results/parameter_sweep.csv` |
| Repeatability | `results/repeatability.csv` |
| Feedback | `results/feedback.csv` |

## 🎓 Project Scope

**Included:** Gemini API, prompt engineering, sentiment classification, model parameter experiments, AI tool comparison, Streamlit, feedback analysis and robustness testing.

**Out of scope:** Agents, RAG, fine-tuning and embeddings.

## 🤖 AI Use Declaration

AI tools were used as assistance during project planning, code development and documentation. The author is responsible for reviewing, testing, understanding and verifying all project outputs, experiment results and explanations. Any AI-generated content used in the final submission will be checked and disclosed according to course requirements.

## 🎥 Project Explanation Video

**Video link:** Add your Google Drive or unlisted YouTube link here after recording.

## 👩‍💻 Author

**Paree Sojitra**  
Data Science & AI/ML Student  
GitHub: [PareeSojitra0803](https://github.com/PareeSojitra0803)

---

⭐ A practical exploration of prompt engineering through real-world airline customer sentiment.
