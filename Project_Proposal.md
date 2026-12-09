# Project Proposal: B-DIAG — Business Diagnostics and Intelligent Decision System

**Course / Track:** F25 — Artificial Intelligence Theory Project  
**Project Name:** B-DIAG (Business Diagnostics and Intelligent Decision System)  
**Version:** 1.0  

---

## 1. Project Title
**B-DIAG: A Multi-Agent AI Business Diagnostics, Root Cause Investigation, and Intelligent Decision Support System**

---

## 2. Introduction
Modern retail, financial, and operational businesses generate substantial volumes of transactional and operational data, yet small and medium enterprises frequently lack the analytical infrastructure to diagnose performance drops early, uncover underlying causes, and evaluate corrective actions systematically. Traditional business intelligence dashboards visualize *what* happened, while standalone chatbots often hallucinate numbers or provide generic advice disconnected from real data.

**B-DIAG** bridges this gap by combining deterministic statistical analysis, classical and ensemble machine learning, and a six-agent collaborative AI architecture—operating 100% on free, open-source technologies with optional local LLM reasoning via Ollama and a complete Python-based analytical fallback.

---

## 3. Problem Statement
When a business experiences performance deterioration—such as a 25% decline in sales, rising operational expenses, eroding profit margins, customer churn, or inventory imbalances—decision-makers face four core challenges:
1. **Schema Heterogeneity:** Real-world business datasets use inconsistent column names (`Sales` vs. `Revenue` vs. `Net_Amount`) and multiple file formats (CSV, Excel, JSON).
2. **Symptom vs. Root Cause Confusion:** Dashboards highlight surface drops without distinguishing correlated observations from verified drivers (e.g., stockouts vs. demand loss vs. price compression).
3. **Unverified AI Advice:** Naive LLM wrappers fabricate metrics or propose generic strategies lacking quantitative backing or risk evaluation.
4. **Cost & Privacy Barriers:** Paid cloud AI APIs introduce recurring costs and expose sensitive financial records externally.

---

## 4. Project Objectives
- Build an end-to-end, free, open-source multi-agent business diagnostics platform requiring zero paid APIs or subscriptions.
- Enable automatic ingestion, schema inference, quality assessment, cleaning, and historical period-over-period comparison across CSV, Excel, and JSON datasets (including multi-file inspection).
- Implement six specialized, cooperating AI agents (Data Analyst, Problem Detector, Root Cause Analyst, Strategy Generator, Decision Evaluator, and Verification Agent) connected via a shared context orchestration pipeline.
- Integrate a Scikit-learn and Statsmodels ML engine covering Regression, Classification, Clustering, Time-Series Forecasting, and Anomaly Detection with leakage prevention and uncertainty reporting.
- Support optional local LLM natural-language reasoning via Ollama while guaranteeing full analytical and reasoning functionality offline via a deterministic Python reasoning engine.
- Deliver an interactive 10-page Streamlit decision dashboard and downloadable ReportLab PDF / CSV executive reports.

---

## 5. Scope
B-DIAG targets three primary business domains:
1. **Retail Business:** Sales volume, unit pricing, product category performance, stockouts, overstocking, and customer retention.
2. **Finance & Financial Operations:** Revenue trends, cost structures, operating expenses, profit margin compression, and financial anomalies.
3. **General Business Operations:** Multi-region performance, operational bottlenecks, order frequency, and resource utilization.

*Out of Scope:* Mandatory paid cloud LLM integrations, automated live ERP write-backs, and unverified black-box decisions without statistical evidence.

---

## 6. Proposed Solution
B-DIAG implements a layered modular architecture:
1. **Data & Feature Layer:** Schema-agnostic ingestion, non-destructive working copies, data quality scoring, statistical hypothesis testing, historical inflection detection, and automated business feature engineering.
2. **Machine Learning Layer:** Automated model selection and comparison across Regression, Classification, K-Means Clustering, Holt-Winters/Trend Forecasting, and Isolation Forest Anomaly Detection.
3. **Multi-Agent Orchestration Layer:** Six specialized agents sharing a structured `AnalysisContext` with strict data provenance—Python calculations remain the single source of truth.
4. **Reasoning & Persistence Layer:** Optional local Ollama LLM enrichment + built-in Python reasoning fallback + SQLite run history persistence.
5. **Presentation & Reporting Layer:** Interactive 10-page Streamlit UI + ReportLab PDF & CSV exports.

---

## 7. Six Specialized AI Agents
| Agent | Core Responsibility |
| :--- | :--- |
| **1. Data Analyst Agent** | Performs EDA, quality scoring, KPI calculation, historical period comparisons, and feature engineering. |
| **2. Problem Detector Agent** | Identifies sales declines, expense surges, churn, stockouts, overstocking, margin drops, and anomalies using statistics and ML. |
| **3. Root Cause Analysis Agent** | Investigates detected problems across products, regions, customers, pricing, and inventory; separates correlation from causation. |
| **4. Strategy Agent** | Generates practical, domain-specific corrective strategies directly mapped to verified problems and root causes. |
| **5. Decision Evaluator Agent** | Compares strategies on expected impact, cost, feasibility, risk, and difficulty; separates actuals from estimates and ranks options. |
| **6. Verification Agent** | Audits math, ML validity, sample sizes, inter-agent consistency, and unsupported claims; can reject unsubstantiated findings. |

---

## 8. Technologies
- **Language:** Python 3.10+
- **Frontend / UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Data & Statistics:** Pandas, NumPy, SciPy, Statsmodels
- **Machine Learning:** Scikit-learn
- **Local AI (Optional):** Ollama (REST API) + Deterministic Python Reasoning Engine
- **Persistence & Reports:** SQLite, ReportLab, OpenPyXL / xlrd
- **Testing & Version Control:** Pytest, Git, GitHub

---

## 9. Methodology
The project follows an iterative, test-driven engineering methodology across eight phases:
1. Architecture setup and dependency specification.
2. Schema-agnostic data ingestion, preprocessing, EDA, historical analysis, and feature engineering.
3. Machine learning pipeline with train/test splits, cross-validation, and leakage guards.
4. Independent implementation of the six agents and shared-context orchestrator.
5. Optional Ollama integration with automatic Python fallback.
6. Multi-page Streamlit UI and ReportLab PDF/CSV report generation.
7. Synthetic 25%-sales-decline retail scenario creation and automated unit/integration testing.
8. Complete technical and academic documentation.

---

## 10. Expected Outcomes
- A fully operational multi-agent business diagnostic application running locally at zero cost.
- Accurate automated detection and root-cause explanation of simulated and user-uploaded business declines (demonstrated via a 25% sales drop benchmark dataset).
- Transparent distinction between hard-coded rules, statistical inference, machine learning predictions, LLM narrative synthesis, and agentic verification.
- Reproducible test suite and publication-ready technical documentation.
