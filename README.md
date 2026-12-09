# B-DIAG — Business Diagnostics and Intelligent Decision System

**Course / Track:** F25 — Artificial Intelligence Theory Project  
**License / Cost:** 100% Free & Open-Source (Zero Paid APIs, Credits, or Subscriptions Required)

---

## Overview

**B-DIAG** is a modular, multi-agent AI business diagnostics and decision-support platform built with Python, Streamlit, Scikit-learn, Statsmodels, SciPy, Plotly, SQLite, and ReportLab.

Users can upload historical business datasets (**CSV**, **Excel `.xlsx`/`.xls`**, **JSON**, or multiple related files) across **Retail Business**, **Finance and Financial Operations**, and **General Business Operations** to receive automated exploratory analysis, historical period-over-period comparisons, problem detection, root-cause investigation, machine learning predictions, ranked corrective strategies, verification audits, and downloadable PDF/CSV reports.

---

## Six Specialized AI Agents

1. **Agent 1 — Data Analyst Agent (`agents/data_analyst.py`):** Performs EDA, schema/quality scoring, KPI computation, automated feature engineering, and historical period comparisons.
2. **Agent 2 — Problem Detector Agent (`agents/problem_detector.py`):** Detects declining sales, expense/cost surges, profit margin compression, customer churn, inventory stockouts, overstocking, and statistical/Isolation Forest anomalies.
3. **Agent 3 — Root Cause Analysis Agent (`agents/root_cause.py`):** Decomposes problems across volume, pricing, categories, regions, customers, and inventory while separating **verified quantitative evidence** from **correlations** and **unverified hypotheses**.
4. **Agent 4 — Strategy Agent (`agents/strategy.py`):** Formulates domain-aligned, actionable strategies directly mapped to verified problems and root causes.
5. **Agent 5 — Decision Evaluator Agent (`agents/decision_evaluator.py`):** Scores and ranks strategies across impact, cost efficiency, feasibility, risk mitigation, and speed while distinguishing **actual baseline measurements** from **forward estimates**.
6. **Agent 6 — Verification Agent (`agents/verification.py`):** Audits arithmetic, sample sizes, ML metrics, correlation/causation separation, and strategy traceability; can **APPROVE**, **APPROVE WITH WARNINGS**, or **REJECT** unsupported findings.

---

## Project Structure

```text
B-DIAG-F25/
├── app.py                        # Streamlit entrypoint (10-page dashboard)
├── requirements.txt              # Free open-source Python dependencies
├── Project_Proposal.md           # Academic project proposal
├── Final_Documentation.md        # Comprehensive technical & AI Theory documentation
├── .gitignore
├── .env.example
├── agents/                       # Six independent specialized AI agents
├── analysis/                     # Ingestion, cleaning, EDA, statistics, historical, features
├── models/                       # Regression, Classification, Clustering, Forecasting, Anomalies
├── orchestration/                # Shared AnalysisContext & sequential AgentManager
├── llm/                          # Optional local Ollama REST client & Python fallback
├── database/                     # SQLite run/problem/strategy persistence
├── reports/                      # ReportLab 15-section PDF & CSV exporters
├── ui/                           # Modular Plotly charts & 10 Streamlit pages
├── data/                         # Synthetic ~25% sales-decline demo generator & sample_data.csv
├── utils/                        # JSON-safe helpers & file/schema validators
└── tests/                        # Unit & integration test suite (pytest)
```

---

## Installation & Running Locally

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14)
- No paid API keys or internet access required after installing dependencies.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Demonstration Dataset (Optional — included in `data/sample_data.csv`)
```bash
python data/generate_sample_data.py
```

### 4. Launch the Streamlit Dashboard
```bash
python -m streamlit run app.py
```
Then open your browser to `http://localhost:8501` and click **Load & Diagnose Synthetic Demo (~25% Sales Drop)** on the Home Dashboard, or upload your own CSV/Excel/JSON data on **Upload Business Data**.

### 5. Run Automated Tests
```bash
python -m pytest -v
```

---

## Optional Local Ollama LLM Setup

B-DIAG runs completely offline using its **Python Deterministic Reasoning Engine**. If you also want natural-language narrative synthesis via a free local LLM:

1. Download and install [Ollama](https://ollama.com/download).
2. Start Ollama (`http://localhost:11434`).
3. Pull an open-source model manually (B-DIAG never auto-downloads large models):
   ```bash
   ollama pull llama3.2
   ```
4. In the B-DIAG sidebar, check **Enable Local Ollama LLM Reasoning** and choose your installed model. All numerical calculations remain 100% Python-verified.

---

## Publishing to GitHub

If initializing and pushing to a GitHub repository:
```bash
git init
git add .
git commit -m "Complete B-DIAG F25 multi-agent business diagnostics platform"
git branch -M main
git remote add origin https://github.com/<your-username>/B-DIAG-F25.git
git push -u origin main
```
