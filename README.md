# Girl Math: Spend Forecast with Time Series & Clustering

> *"It was on sale, so it's basically free."*

An end-to-end machine learning project on **1,067,371 real e-commerce transactions** from the **UCI Online Retail II** dataset (2 years of UK retail data, Dec 2009 – Dec 2011), combining unsupervised clustering, time-series forecasting, and customer-level regression into one cohesive spend-analytics story.

---

## What It Does

| Module | Technique | Output |
|---|---|---|
| Data Cleaning & EDA | Pandas audit pipeline | 709,449 clean UK rows, 5,329 customers |
| Spender Type Discovery | RFM + K-Means++ (k=4) + 2D PCA | 4 distinct personas |
| Macro Revenue Forecast | Damped Holt-Winters vs Seasonal-Ridge | Monthly UK spend + Q4 holiday spikes |
| Next-Month Spend Prediction | Ridge Regression (chronological split) | 30.2% RMSE improvement over naive |

---

## Girl-Math Spender Types

| Spender Type | Customers | Share | Median Spend | Median Orders | Q4 Holiday Share |
|---|---:|---:|---:|---:|---:|
| 💎 Splurgers (VIPs) | 1,380 | 25.90% | £3,832 | 11 | 40% |
| 🗓️ Regulars | 1,534 | 28.79% | £1,176 | 3 | 21% |
| 🎄 Holiday Shoppers | 1,229 | 23.06% | £402 | 1 | **91%** |
| 💤 Occasional / Lapsed | 1,186 | 22.26% | £237 | 1 | 6% |

---

## Visualizations

### EDA: Monthly Trends, Holiday Spikes & Customer Distributions
![EDA Overview](outputs/figures/eda_overview.png)

### RFM K-Means Clustering & 2D PCA
![RFM KMeans PCA](outputs/figures/rfm_kmeans_pca.png)

### Monthly UK Spend Forecast (Holt-Winters vs Seasonal-Ridge)
![Time Series Forecast](outputs/figures/timeseries_forecast.png)

### Customer Next-Month Spend — Actual vs Predicted & Slice Error
![Regression Evaluation](outputs/figures/regression_test_evaluation.png)

---

## Project Structure

```
girl-math-spend-forecast/
├── src/
│   ├── download_data.py           # Downloads UCI Online Retail II (.xlsx)
│   ├── girl_math_pipeline.py      # Data cleaning, RFM features, panel builder
│   ├── run_girl_math_pipeline.py  # Full reproducible train / eval / plot pipeline
│   └── generate_ipynb.py          # Generates the narrative .ipynb
├── app/
│   └── streamlit_app.py           # Interactive "Girl Math Calculator" (Streamlit)
├── outputs/
│   ├── figures/                   # EDA, PCA, time-series, regression plots
│   ├── metrics_summary.json       # All model metrics
│   └── spender_types.csv          # Cluster profiles
├── girl_math_spend_forecast.ipynb # Narrative notebook with embedded results
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<your-username>/girl-math-spend-forecast.git
cd girl-math-spend-forecast

# 2. Install dependencies
python -m venv .venv
# Windows:
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Mac/Linux:
source .venv/bin/activate && pip install -r requirements.txt

# 3. Download data (~45 MB)
python src/download_data.py

# 4. Run full ML pipeline (generates outputs/)
python src/run_girl_math_pipeline.py

# 5. Launch the interactive Girl Math Calculator
streamlit run app/streamlit_app.py
```

---

## Key Results

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Naive (Last Month Spend) | £201.26 | £1,064.50 | -0.283 |
| **Ridge Regression** | **£213.35** | **£743.04** | **+0.375** |

> Ridge Regression with rolling/lagged spend, recency, and spender-type features achieves a **30.2% RMSE reduction** over the naive baseline.

---

## Dataset

**UCI Online Retail II** — Real UK e-commerce transactions from a registered non-store online retailer, Dec 2009 to Dec 2011.
- Source: [UCI ML Repository #502](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- License: CC BY 4.0

> **Note:** The `data/` folder is git-ignored. Run `python src/download_data.py` to fetch the dataset automatically (~45 MB download).

---

## Tech Stack

`Python 3.12` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `scipy` · `statsmodels` · `streamlit`
