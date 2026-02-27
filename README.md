# 🕵️ Anomaly Detection on Credit Card Transactions with LLM Agents

A machine learning project that combines classical unsupervised anomaly detection methods with an LLM-powered agent (GPT-4o-mini via LangChain) to detect fraudulent credit card transactions.

---

## 📌 Project Overview

This project explores multiple anomaly detection algorithms on a highly imbalanced credit card fraud dataset. It then wraps those algorithms as **LangChain tools** and plugs them into a GPT-4o-mini agent — allowing you to query and compare detection methods using natural language.

---

## 🗂️ Dataset

**Credit Card Fraud Detection** — [Kaggle (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions, of which only 492 (0.17%) are fraudulent
- Features V1–V28 are PCA-transformed (anonymized), plus `Time` and `Amount`
- Labels (`Class`) are used **only for evaluation**, not training — all methods are unsupervised

A stratified sample of **20,000 transactions** (all 492 frauds + random normal) is used for training and comparison.

---

## 🔍 Anomaly Detection Methods

| Method | Approach | Threshold |
|---|---|---|
| Z-Score | Flag if any feature has \|Z\| > 3 | Fixed |
| PCA Reconstruction | Fit PCA (95% variance), flag high reconstruction error | 97.5th percentile |
| Isolation Forest | Random tree-based isolation | 2.5% contamination |
| LOF | Local Outlier Factor (density-based) | 2.5% contamination |
| GMM | Gaussian Mixture Model, flag low log-likelihood | 2.5th percentile (BIC-selected K) |
| Kernel PCA | RBF kernel PCA reconstruction error | 97.5th percentile |

---

## 🤖 LLM Agent

The project uses **LangChain** + **GPT-4o-mini** to create an intelligent agent with 5 tools:

- `data_summary` — returns dataset statistics
- `z_score_detection` — runs Z-Score and returns metrics
- `isolation_forest_detection` — runs Isolation Forest and returns metrics
- `pca_reconstruction_detection` — runs PCA reconstruction and returns metrics
- `gmm_detection` — runs GMM and returns metrics

You can ask the agent natural language questions like:

```
"Compare Isolation Forest and GMM for detecting fraud. Which one is better?"
"Run all available anomaly detection methods and tell me which has the best overall performance."
"Why might some fraud transactions be missed by all methods?"
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/Anomaly-Detection-Creditcard-With-Agents.git
cd Anomaly-Detection-Creditcard-With-Agents
```

### 2. Install dependencies

```bash
pip install kagglehub langchain==0.3.0 langchain-core==0.3.0 langchain-openai==0.2.0
pip install scikit-learn pandas numpy matplotlib seaborn
```

### 3. Set your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-your-key-here
```

Then in the notebook:

```python
from dotenv import load_dotenv
load_dotenv()
```

Or set it directly in the environment before running.

### 4. Run the notebook

Open `Agents_anamoly.ipynb` in VS Code or Jupyter and run all cells.

---

## 📁 Project Structure

```
├── Agents_anamoly.ipynb   # Main notebook
├── .env                   # API key (never commit this!)
├── .gitignore
└── README.md
```

---

## ⚠️ Notes

- Make sure your `.gitignore` includes `.env` and `__pycache__/` to avoid committing secrets or junk files
- The Kaggle dataset is downloaded automatically via `kagglehub` — no manual download needed
- All detection methods are **unsupervised** (labels are only used to evaluate performance after the fact)

---

## 🛠️ Tech Stack

- Python 3.12
- scikit-learn
- LangChain 0.3 + LangChain-OpenAI
- OpenAI GPT-4o-mini
- pandas, numpy, matplotlib, seaborn
- kagglehub
