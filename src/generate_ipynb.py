"""Write girl_math_spend_forecast.ipynb using stdlib json (avoids nbformat/rpds DLL issue)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def main():
    metrics_path = ROOT / "outputs" / "metrics_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    audit = metrics["audit"]
    ts = metrics["timeseries"]
    reg = metrics["regression"]

    cells = [
        md_cell("""# Girl Math: Spend Forecast with Time Series & Clustering

> *"It was on sale, so it's basically free."*

This notebook implements the **Girl Math Spend Forecast** ML pipeline on **1,067,371 real transactions** from the **UCI Online Retail II** dataset (2 years of UK-focused retail data, Dec 2009 – Dec 2011):
1. **Data Hygiene & EDA:** Audit missing values, cancellations, and the partial Dec 2011 window.
2. **Spender Type Clustering (RFM + K-Means++):** Segment **5,329 UK customers** into *Splurgers (VIPs)*, *Regulars*, *Holiday Shoppers*, and *Occasional / Lapsed*, and visualize in 2D PCA.
3. **Macro Time Series Forecasting:** Forecast monthly UK revenue trends and Q4 holiday spikes.
4. **Customer-Level Next-Month Spend Regression:** Predict each customer's next-month spend using chronological splits and slice-based error analysis."""),

        code_cell("""from pathlib import Path
import sys
sys.path.insert(0, str(Path(".").resolve() / "src"))
from run_girl_math_pipeline import main as run_pipeline

run_pipeline()"""),

        md_cell(f"""### 1. Data Cleaning & Schema Audit

- **Raw dataset:** `{audit['raw_rows']:,}` transactions across 8 columns (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`), with **91.94%** from the **United Kingdom**.
- **Missing values:** `Customer ID` is missing in `{audit['missing_customer_id_rows']:,}` rows (~22.8%, guest/untracked orders), and `Description` is missing in `{audit['missing_description_rows']:,}` rows. Rows without `Customer ID` are dropped so customer histories remain uncorrupted.
- **Anomalies & Partial Month:** Removed `{audit['cancelled_rows']:,}` cancelled invoices (`Invoice` starting with `'C'`), `{audit['non_positive_qty_rows']:,}` non-positive quantities, `{audit['non_positive_price_rows']:,}` non-positive prices, and `{audit['partial_dec_2011_rows']:,}` rows from the partial 9-day **December 2011** window.
- **Clean UK analytical base:** `{audit['clean_uk_rows']:,}` transactions, `{audit['unique_uk_customers']:,}` unique UK customers, `{audit['unique_uk_invoices']:,}` invoices across 24 complete months (`2009-12` to `2011-11`).

![EDA Overview](outputs/figures/eda_overview.png)"""),

        md_cell(f"""### 2. RFM + K-Means Spender Types & 2D PCA

We standardize `log1p(Recency)`, `log1p(Frequency)`, `log1p(Monetary)`, `log1p(AvgBasketSpend)`, and `HolidaySpendShare` (Q4 spend fraction) across all `{audit['unique_uk_customers']:,}` UK customers and run K-Means++ (`k=4`, 2D PCA explains `{metrics['pca_explained_variance_2d']:.1%}` of variance):

| Spender Type | Customers | Share | Median Recency | Median Orders | Median Total Spend | Median Basket | Mean Q4 Holiday Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Splurgers (VIPs)** | 1,380 | 25.90% | 16 days | 11 | £3,832.81 | £341.64 | 40% |
| **Regulars** | 1,534 | 28.79% | 177 days | 3 | £1,175.99 | £350.31 | 21% |
| **Holiday Shoppers** | 1,229 | 23.06% | 55 days | 1 | £401.77 | £233.76 | 91% |
| **Occasional / Lapsed** | 1,186 | 22.26% | 383.5 days | 1 | £237.22 | £152.96 | 6% |

![RFM K-Means PCA](outputs/figures/rfm_kmeans_pca.png)"""),

        md_cell(f"""### 3. Macro Time Series Forecasting: Monthly Trend & Holiday Spikes

- **Chronological Split:** Train (`2009-12` to `2011-05`, 18 months), Validation (`2011-06` to `2011-08`, 3 summer months), Test (`2011-09` to `2011-11`, 3 Q4 ramp months).
- **Validation:** Damped-trend **Holt-Winters** achieved RMSE `£{ts['val_holt_winters']['RMSE']:,.0f}` vs **Seasonal-Ridge** RMSE `£{ts['val_seasonal_ridge']['RMSE']:,.0f}`.
- **Key Insight:** Selecting a non-seasonal damped trend on summer validation (`Jun–Aug`) under-predicts the sharp Q4 holiday spike on the `Sep–Nov 2011` test set (Test MAE `£{ts['test_metrics']['MAE']:,.0f}`, MAPE `{ts['test_metrics']['MAPE_pct']:.2f}%`), illustrating why seasonal validation windows matter in retail forecasting.

![Time Series Forecast](outputs/figures/timeseries_forecast.png)"""),

        md_cell(f"""### 4. Customer-Level Next-Month Spend Regression

Using a `{reg['panel_rows']:,}`-row customer-month panel with strict chronological splits (Train: `{reg['train_rows']:,}`, Val: `{reg['val_rows']:,}`, Test: `{reg['test_rows']:,}`) and training-only preprocessing:

- **Test Set (`2011-09` & `2011-10` predicting `2011-10` & `2011-11`):**
  - **Naive Baseline (Last Month Spend):** MAE `£{reg['test_naive']['MAE']:.2f}`, RMSE `£{reg['test_naive']['RMSE']:.2f}`, $R^2$ = `{reg['test_naive']['R2']:.3f}`
  - **Ridge Regression (Selected Best):** MAE `£{reg['test_best']['MAE']:.2f}`, RMSE `£{reg['test_best']['RMSE']:.2f}`, $R^2$ = `{reg['test_best']['R2']:.3f}`

![Regression Test Evaluation](outputs/figures/regression_test_evaluation.png)"""),

        md_cell("""### 5. Conclusion

1. **Spender Types:** Nearly **26%** of UK customers are **Splurgers (VIPs)** driving high repeat volume (median 11 orders, £3,833 total spend), **29%** are **Regulars**, **23%** are **Holiday Shoppers** (91% of their spend occurs in Q4), and **22%** are **Occasional / Lapsed**.
2. **Time Series:** Retail spend spikes sharply every Oct–Nov; models validated only on summer months underestimate Q4 surges unless seasonal structure is preserved.
3. **Next-Month Spend Prediction:** **Ridge Regression** with lagged spend, order count, basket size, recency, and spender-type features reduces test RMSE by **30.2%** vs the naive last-month baseline (£743.04 vs £1,064.50, $R^2 = 0.375$)."""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "girl_math_spend_forecast.ipynb"
    out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Created {out}")


if __name__ == "__main__":
    main()
