# Final Technical Documentation: B-DIAG — Business Diagnostics and Intelligent Decision System

**Course / Track:** F25 — Artificial Intelligence Theory Project  
**System Name:** B-DIAG (Business Diagnostics and Intelligent Decision System)  
**Environment Verified:** Python 3.14.6 on Windows  

---

## 1. Introduction

**B-DIAG** is an open-source, multi-agent AI business diagnostics and decision-support platform built for **Retail Business**, **Finance and Financial Operations**, and **General Business Operations**. Unlike static dashboards that only display surface metrics or ungrounded chatbots that fabricate numbers, B-DIAG unifies deterministic statistical computation, Scikit-learn/Statsmodels machine learning, six collaborating AI agents, optional local LLM narrative reasoning via Ollama, SQLite audit persistence, and automated ReportLab PDF/CSV reporting.

Every numerical insight in B-DIAG is grounded in verified Python computations. The entire platform runs locally without paid API keys, cloud credits, or internet access after dependency installation.

---

## 2. Problem Definition

Organizations facing revenue declines, margin compression, rising expenses, customer churn, or inventory imbalances require answers to five sequential questions:
1. **What changed in our historical data, and when did it begin?**
2. **Which changes are statistically significant problems versus random noise?**
3. **What operational or segment factors explain the problem (without confusing correlation with causation)?**
4. **Which corrective strategies maximize business impact relative to cost, feasibility, and risk?**
5. **Are all calculations, model outputs, and recommendations mathematically consistent and evidence-backed?**

B-DIAG automates this end-to-end diagnostic reasoning pipeline across heterogeneous CSV, Excel, and JSON business datasets.

---

## 3. System Architecture

B-DIAG follows a modular six-layer architecture:

```text
+-------------------------------------------------------------------------+
|                    Presentation Layer (Streamlit UI)                     |
|  app.py  |  ui/pages.py (10 Pages)  |  ui/charts.py (Plotly Visuals)     |
+------------------------------------+------------------------------------+
                                     |
+------------------------------------v------------------------------------+
|              Multi-Agent Orchestration Layer (orchestration/)            |
|  AgentManager (Sequential Coordinator)  |  AnalysisContext (Shared State)|
+------------------------------------+------------------------------------+
                                     |
        +----------------------------+----------------------------+
        v                            v                            v
+---------------+          +-------------------+        +-----------------+
| Six AI Agents |          |  ML Engine        |        | Reasoning Layer |
| (agents/)     |          |  (models/)        |        | (llm/)          |
| 1. Analyst    |          | - Regression      |        | - Ollama (Opt.) |
| 2. Problem    |          | - Classification  |        | - Python Engine |
| 3. Root Cause |          | - Clustering      |        |   Fallback      |
| 4. Strategy   |          | - Forecasting     |        +-----------------+
| 5. Evaluator  |          | - Anomaly Detect  |
| 6. Verifier   |          +-------------------+
+-------+-------+                    |
        |                            |
+-------v----------------------------v------------------------------------+
|            Data Ingestion, Cleaning & Analytical Core (analysis/)        |
|  data_loader.py | preprocessing.py | eda.py | statistics.py             |
|  historical_analysis.py | feature_engineering.py                         |
+------------------------------------+------------------------------------+
                                     |
+------------------------------------v------------------------------------+
|               Persistence & Reporting (database/, reports/)              |
|  SQLite (db_manager.py) | ReportLab PDF (pdf_generator.py) | CSV Export  |
+-------------------------------------------------------------------------+
```

---

## 4. Functional Requirements

| ID | Requirement | Implementation |
| :--- | :--- | :--- |
| FR-1 | Support CSV, Excel (`.xlsx`, `.xls`), JSON, and multi-file upload | `analysis/data_loader.py` |
| FR-2 | Schema-agnostic column role inference + manual override | `auto_detect_columns` + UI mapper |
| FR-3 | Multi-dataset relationship inspection without unsafe auto-merging | `inspect_multiple_datasets` + `merge_related_datasets` |
| FR-4 | Non-destructive cleaning preserving original data | `clean_dataset` (`raw_df.copy(deep=True)`) |
| FR-5 | EDA, statistical testing, historical period comparison, decline onset | `eda.py`, `statistics.py`, `historical_analysis.py` |
| FR-6 | Automated business feature engineering with formula transparency | `feature_engineering.py` |
| FR-7 | Regression, Classification, Clustering, Forecasting, Anomaly Detection | `models/*.py` |
| FR-8 | Six sequential cooperating agents exchanging `AnalysisContext` | `agents/*.py`, `orchestration/*.py` |
| FR-9 | Optional local Ollama LLM + full offline Python fallback | `llm/ollama_provider.py`, `llm/provider_manager.py` |
| FR-10 | 10-page interactive Streamlit dashboard & SQLite run history | `app.py`, `ui/pages.py`, `database/db_manager.py` |
| FR-11 | 15-section ReportLab PDF report & CSV exports | `reports/pdf_generator.py`, `reports/csv_exporter.py` |

---

## 5. Non-Functional Requirements

- **Zero Paid Dependencies:** Uses exclusively free open-source libraries; no mandatory external API keys or credits.
- **Security & Reliability:** Uploaded files are parsed as data only (never executed); file extensions and size limits are enforced by `utils/validators.py`; original `raw_df` is never mutated.
- **Data Leakage Prevention:** Regression and classification pipelines explicitly strip target derivatives (`eng_profit`, `eng_profit_margin_pct`, etc.) and construct churn targets strictly from baseline behavior prior to the observation cutoff.
- **Explainability & Auditability:** Correlation is explicitly distinguished from causation; measured actuals are separated from forward estimates; Agent 6 audits upstream math and can reject unsupported claims.

---

## 6. Technologies Used

- **Core Runtime:** Python 3.14.6 (compatible with Python 3.10+)
- **Web Dashboard:** Streamlit (`1.68.0`), Plotly (`7.2.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`)
- **Data & Statistics:** Pandas (`3.0.3`), NumPy (`2.5.1`), SciPy (`1.18.1`), Statsmodels (`0.15.0`)
- **Machine Learning:** Scikit-learn (`1.9.1`)
- **File Parsing & Reporting:** OpenPyXL (`3.1.5`), xlrd (`2.0.2`), ReportLab (`5.1.3`)
- **Persistence & Integration:** SQLite (`sqlite3` stdlib), Requests (`2.34.2`) for optional local Ollama REST API
- **Testing:** Pytest (`9.2.0`)

---

## 7. Dataset Description

B-DIAG includes a built-in synthetic retail benchmark dataset at `data/sample_data.csv` (generated by `data/generate_sample_data.py`), clearly tagged `[SYNTHETIC_DEMO]`:
- **Records & Span:** 2,540 transactional records across 18 months (`2025-01-01` to `2026-06-28`).
- **Fields:** `Date`, `Product_ID`, `Product_Category`, `Quantity`, `Unit_Price`, `Revenue`, `Cost`, `Operating_Expense`, `Profit`, `Customer_ID`, `Region`, `Inventory`, `Data_Source`.
- **Embedded Diagnostic Scenario (~25% Sales Decline):**
  - Months 1–12 (`2025-01` to `2025-12`): Healthy baseline averaging `$38,018.34`/month.
  - Months 13–18 (`2026-01` to `2026-06`): Sustained revenue decline onset at `2026-01-01`, dropping to `$29,360.30`/month (`-22.77%`), accompanied by Electronics stockouts, ~40.45% baseline customer churn, West/South regional softness, rising unit costs, margin compression (`-13.73` percentage points), and overstocking in Apparel and Home & Decor.

---

## 8. Historical Analysis Methodology

1. **Chronological Aggregation:** Transactions are aggregated monthly (`freq="ME"`) or weekly (`freq="W"`) when span < 60 days.
2. **Decline Onset Detection (`_detect_decline_onset`):** Compares each period against the initial baseline mean; identifies the earliest persistent drop `<= -12%` where subsequent periods remain depressed (`<= -10%`).
3. **Normalized Segment Attribution (`_breakdown_dimension`):** Computes monthly run-rates (`sum / months_in_period`) across `product_category`, `region`, and `product_id` so unequal baseline and recent durations are compared fairly.
4. **Statistical Hypothesis Testing (`analysis/statistics.py`):** Applies Welch's unequal-variance t-test, Mann-Whitney U test, Cohen's *d* effect size, linear trend regression (`linregress`), Pearson/Spearman correlations, and one-way ANOVA.

---

## 9. Machine Learning Techniques

| Module | Algorithms Compared | Validation & Guardrails |
| :--- | :--- | :--- |
| **Regression** (`models/regression.py`) | Linear Regression, Decision Tree Regressor, Random Forest Regressor | Chronological 80/20 split (when dates exist); excludes derived financial ratios & IDs to prevent target leakage; reports R², MAE, RMSE, and 95% prediction interval (`±1.96 × residual_std`). |
| **Classification** (`models/classification.py`) | Logistic Regression, Decision Tree Classifier, Random Forest Classifier | Stratified 75/25 split; derives leak-free Customer Churn target from early-period RFM features (`<65%` timeline) predicting late-period inactivity (`>=65%`), or falls back to Low-Margin Order Risk; reports Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix. |
| **Clustering** (`models/clustering.py`) | K-Means (`k = 2..5`) | Standardizes customer RFM (Recency, Frequency, Monetary) or numeric record features; selects optimal `k` maximizing Silhouette Score; assigns business segment labels. |
| **Forecasting** (`models/forecasting.py`) | Holt-Winters Exponential Smoothing vs. Linear Trend Regression | Holdout backtest on trailing periods (MAE, RMSE, MAPE); generates multi-step forecasts with horizon-scaled 95% prediction intervals. |
| **Anomaly Detection** (`models/anomaly_detection.py`) | Time-Series Z-Score (`|z| >= 1.75`) + Isolation Forest (`contamination=0.05`) | Flags abnormal period spikes/drops and multivariate transaction outliers with primary deviation explanation. |

---

## 10. Feature Engineering

`analysis/feature_engineering.py` automatically creates derived business features when source columns are present and ranks them via Mutual Information (`mutual_info_regression`):
- `eng_profit`: `Revenue - Cost - Expense` (when `Profit` is unmapped)
- `eng_profit_margin_pct`: `(Profit / Revenue) * 100`
- `eng_revenue_per_unit`: `Revenue / Quantity`
- `eng_cost_ratio_pct`: `((Cost + Expense) / Revenue) * 100`
- `eng_inventory_turnover_proxy`: `Quantity / max(Inventory, 1)`
- `eng_month`, `eng_day_of_week`, `eng_quarter`: Calendar temporal indicators
- `eng_rolling_10tx_revenue`: 10-transaction rolling average revenue
- `eng_monthly_revenue_total` & `eng_monthly_sales_growth_pct`: Monthly revenue & MoM growth %
- `eng_customer_purchase_frequency` & `eng_customer_avg_order_value`: Customer-level behavioral aggregates

---

## 11. Six Agent Responsibilities & Workflow

1. **Data Analyst Agent (`DataAnalystAgent`):** Executes EDA, quality scoring, feature engineering, KPI calculation, and historical period comparisons.
2. **Problem Detector Agent (`ProblemDetectorAgent`):** Evaluates KPI thresholds, statistical tests, segment drops, churn, stockouts/overstock, and Isolation Forest anomalies to emit ranked `DetectedProblem` items.
3. **Root Cause Analysis Agent (`RootCauseAgent`):** Investigates each detected problem across volume, AOV, unit price, categories, regions, churn, and stockouts—categorizing findings into *Verified Quantitative Evidence*, *Correlated Factors*, and *Unverified Hypotheses*.
4. **Strategy Agent (`StrategyAgent`):** Generates domain-tailored corrective strategies mapped to specific problem IDs with actions, estimated cost levels, and `[ESTIMATE]` impact ranges.
5. **Decision Evaluator Agent (`DecisionEvaluatorAgent`):** Applies a weighted multi-criteria scoring matrix (Impact 35%, Cost Efficiency 20%, Feasibility 20%, Risk Mitigation 15%, Speed 10%) to rank strategies and highlight pros/cons.
6. **Verification Agent (`VerificationAgent`):** Independently audits profit/margin arithmetic, percentage-change math, sample adequacy, ML model quality, correlation/causation separation, and strategy-to-problem traceability—returning `APPROVED`, `APPROVED_WITH_WARNINGS`, or `REJECTED`.

### Agent Orchestration Sequence
`User Upload / Demo Load` → `clean_dataset()` → **Agent 1 (Data Analyst)** → **ML Engine** → **Agent 2 (Problem Detector)** → **Agent 3 (Root Cause)** → **Agent 4 (Strategy)** → **Agent 5 (Decision Evaluator)** → **Agent 6 (Verification)** → **SQLite Persistence & PDF/CSV Reports**.

---

## 12. AI Theory Academic Mapping

B-DIAG explicitly demonstrates the core paradigms of modern Artificial Intelligence:

| Paradigm | Role in B-DIAG |
| :--- | :--- |
| **Traditional Hard Coding** | Deterministic rules, file/schema validators, arithmetic KPI formulas, safety thresholds (`low_stock <= 5`), and SQLite CRUD operations. Predictable and exact, but unable to generalize or weigh conflicting narratives alone. |
| **Statistics & EDA** | Descriptive distributions, Welch's t-tests, Mann-Whitney U tests, ANOVA, Pearson/Spearman correlations, and linear trend p-values separating signal from random noise. |
| **Machine Learning** | Learns predictive patterns from data without explicit rules: Random Forest / Linear / Decision Tree regression & classification, K-Means RFM clustering, Holt-Winters forecasting, and Isolation Forest anomaly detection. |
| **LLM Reasoning (Optional Local Ollama)** | Translates verified structured JSON facts into executive natural-language narratives; strictly prohibited from generating or modifying numerical metrics. |
| **Agentic AI & Multi-Agent Orchestration** | Decomposes complex diagnostics into six autonomous role-specialized agents communicating over a shared `AnalysisContext`, culminating in an adversarial/auditing `VerificationAgent` that rejects unsupported claims. |

---

## 13. Implementation Details & Synthetic Benchmark Results

Observed end-to-end execution results on `data/sample_data.csv` (2,540 rows):
- **KPIs:** Total Revenue = `$632,381.90`, Total Cost = `$369,870.59`, Total Operating Expense = `$85,581.98`, Total Profit = `$176,929.33`, Profit Margin = `27.98%`.
- **Decline Detection:** Onset detected at `2026-01-01` (pre-onset avg `$38,018.34`/month → post-onset avg `$29,360.30`/month, **`-22.77%`**).
- **Detected Problems (6):** `PROB_SALES_DECLINE`, `PROB_MARGIN_DROP` (`-13.73` pp), `PROB_CUSTOMER_CHURN` (`40.45%` churn), `PROB_INVENTORY_SHORTAGE`, `PROB_SEGMENT_UNDERPERFORMANCE`, `PROB_ANOMALIES`.
- **ML Suite:**
  - Regression (`Revenue`): `Random Forest Regressor` (`R² = 0.9935`, `MAE = 4.8`, `RMSE = 11.73`, 95% Interval `±21.78`).
  - Classification (`Customer Churn Risk`): `Decision Tree Classifier` (`Accuracy = 0.4909`, `F1 = 0.4167`) — demonstrating honest reporting when synthetic random customer sampling limits predictive signal.
  - Clustering (Customer RFM): `k = 3`, `Silhouette Score = 0.3452`.
  - Forecasting (`Revenue`): `Holt-Winters Exponential Smoothing`, Next Period Forecast = `$26,703.02`.
- **Top Strategy:** `Dynamic Reorder Points & Overstock Clearance Rebalancing` (Score `8.64/10`).
- **Verification Verdict:** `APPROVED` (`8/8` checks passed).

---

## 14. Capturing Dashboard Screenshots

To capture screenshots of the live dashboard for academic submission:
1. Run `python -m streamlit run app.py`.
2. Open `http://localhost:8501` in a browser.
3. Click **Load & Diagnose Synthetic Demo (~25% Sales Drop)** on the Home Dashboard.
4. Navigate through each of the 10 sidebar pages (`Home Dashboard`, `Upload Business Data`, `Historical Data Analysis`, `Exploratory Data Analysis`, `Business Problem Detection`, `Root Cause Analysis`, `Machine Learning and Predictions`, `AI Agents Workspace`, `Strategy Comparison`, `Final Business Report`) and capture screenshots (`Win + Shift + S` on Windows).

---

## 15. Testing Results

All automated unit, integration, and UI smoke tests were executed after the final code edit:
- **Command:** `python -m pytest -v`
  - **Result:** **10 passed in 31.89s** (`0` failed, `0` skipped):
    - `tests/test_agents.py`: 3/3 passed (full 6-agent orchestration + SQLite + PDF/CSV exports; `VerificationAgent` rejection of unsupported/inconsistent claims; graceful Ollama offline fallback).
    - `tests/test_analysis.py`: 2/2 passed (non-destructive preprocessing preserving `raw_df`; synthetic ~25% decline & feature engineering verification).
    - `tests/test_data_loader.py`: 4/4 passed (CSV non-fixed column mapping; Excel & JSON ingestion; multi-dataset related vs. unrelated inspection & merge; invalid file rejection).
    - `tests/test_models.py`: 1/1 passed (Regression with leakage guards, Classification, Clustering, Forecasting, Anomaly Detection).
- **UI Verification:** Streamlit `AppTest` (`streamlit.testing.v1.AppTest`) executed `app.py`, ran the synthetic demo diagnostic pipeline, and navigated across all **10 dashboard pages** with zero exceptions.

---

## 16. Limitations

1. **Observational Data Boundaries:** Without external market, competitor, or customer-support datasets, root causes outside the uploaded schema remain explicitly flagged as hypotheses.
2. **Heuristic Strategy Estimates:** Strategy budget and revenue-recovery estimates are heuristic baselines derived from current revenue scale, not guaranteed causal forecasts.
3. **Short Time-Series Constraints:** Forecasting requires at least 4 historical periods; fewer periods automatically disable time-series forecasting with an explanatory notice.
4. **Local Ollama Availability:** Natural-language LLM synthesis requires the user to separately install Ollama and pull a local model; otherwise B-DIAG operates via its Python Deterministic Reasoning Engine.

---

## 17. Future Enhancements

- Support multi-table relational schema graphs and automated SQL/Parquet connectors.
- Add causal uplift modeling / difference-in-differences estimation when campaign flags are present.
- Add user-configurable strategy scoring weights in the UI.
- Support optional plugin adapters for external open-weight inference servers (e.g., vLLM / llama.cpp).

---

## 18. Conclusion

B-DIAG demonstrates how statistical analysis, Scikit-learn/Statsmodels machine learning, and a structured six-agent verification architecture can collaborate to turn raw, inconsistently named business spreadsheets into auditable executive decisions—completely free, offline-capable, and grounded in reproducible Python evidence.

---

## 19. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
2. McKinney, W. (2010). *Data Structures for Statistical Computing in Python (Pandas)*. SciPy Proceedings.
3. Virtanen, P., et al. (2020). *SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python*. Nature Methods.
4. Seabold, S., & Perktold, J. (2010). *Statsmodels: Econometric and Statistical Modeling with Python*. SciPy Proceedings.
5. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE International Conference on Data Mining (ICDM).
6. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
7. Wooldridge, M. (2009). *An Introduction to MultiAgent Systems* (2nd ed.). Wiley.
8. Streamlit Documentation & ReportLab User Guide (open-source Python ecosystem).
