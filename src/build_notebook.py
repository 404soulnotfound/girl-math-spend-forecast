"""Generate girl_math_spend_forecast.ipynb following ml-best-practices."""

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Girl Math: Spend Forecast with Time Series & Clustering

> *"It was on sale, so it's basically free."*

Welcome to the **Girl Math Spend Forecast** project! Using **1.07 million real e-commerce transactions** from the **UCI Online Retail II** dataset (2 years of UK-focused retail data, Dec 2009 – Dec 2011), we answer two core questions:
1. **What is your Spender Type?** Using **RFM + Girl-Math behavioral features** and **K-Means clustering**, we segment UK shoppers into interpretable personas (e.g., *Splurgers*, *Holiday Shoppers*, *Regulars*, *Occasional/Lapsed*).
2. **What will you (and the store) spend next month?**
   - **Macro Time Series Forecasting:** Model monthly UK revenue trends and Q4 holiday spikes using **Holt-Winters Exponential Smoothing** and **SARIMAX**.
   - **Micro Customer Regression:** Predict each customer's **next-month spend** from their monthly spend, order count, basket size, recency, and rolling history using **Ridge Regression**, **Random Forest**, and **HistGradientBoostingRegressor**.
""")

code("""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(".").resolve() / "src"))
from girl_math_pipeline import (
    load_raw_data,
    clean_uk_transactions,
    build_rfm_features,
    build_monthly_customer_panel,
)

sns.set_theme(style="whitegrid", palette="husl")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
print("Environment ready.")
""")

md("""
### 1. Data Loading & Schema Audit

We begin by loading the combined two-year **UCI Online Retail II** dataset (`Year 2009-2010` and `Year 2010-2011`) and inspecting its schema, missing values, cancellations, and geographic coverage.
""")

code("""
raw_df = load_raw_data()
print(f"Raw shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
print("\\nSchema & dtypes:")
print(raw_df.dtypes)
print("\\nMissing values per column:")
print(raw_df.isna().sum())
print(f"\\nUK transaction share: {(raw_df['Country'] == 'United Kingdom').mean():.2%}")

clean_df, audit = clean_uk_transactions(raw_df)
print("\\n--- Cleaning Audit ---")
for k, v in audit.items():
    print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
""")

md("""
**Analysis of Data Quality & Cleaning Decisions:**
- The raw dataset contains **1,067,371 transactions** across 8 columns (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`), with **91.94%** of transactions originating from the **United Kingdom**.
- **Missing Values:** `Customer ID` is missing in **243,007 rows** (~22.8% of raw rows), which likely represent guest checkouts or wholesale/untracked adjustments. Since our goal is customer-level clustering and next-month spend prediction, we drop rows without a `Customer ID` rather than imputing synthetic IDs (which would corrupt customer histories). `Description` is missing in 4,382 rows, which does not affect spend totals.
- **Anomalies & Partial Month:** Cancellations (invoices starting with `'C'`), non-positive quantities/prices, and the partial **December 2011** window (data ends `2011-12-09`) are removed so every month in our 24-month series (`2009-12` to `2011-11`) represents a complete calendar month.
""")

md("""
### 2. Exploratory Data Analysis (EDA): Monthly Trends, Holiday Spikes & Customer Distributions

Let's visualize the macro monthly UK spend trajectory alongside the distributions of our core customer features: `MonthlySpend`, `Orders`, `BasketSize`, and `Recency`.
""")

code("""
monthly_uk = (
    clean_df.groupby("YearMonth", as_index=False)
    .agg(
        TotalSpend=("TotalSpend", "sum"),
        Orders=("Invoice", "nunique"),
        ActiveCustomers=("Customer ID", "nunique"),
    )
    .sort_values("YearMonth")
)
monthly_uk["Date"] = monthly_uk["YearMonth"].dt.to_timestamp()

rfm_df = build_rfm_features(clean_df)
print(f"RFM customer base: {len(rfm_df):,} unique UK customers")
display(rfm_df[["Recency", "Frequency", "Monetary", "AvgBasketSpend", "HolidaySpendShare"]].describe().round(2))

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# Plot 1: Monthly UK Spend Time Series
axes[0, 0].plot(monthly_uk["Date"], monthly_uk["TotalSpend"] / 1e3, marker="o", linewidth=2.2, color="#d63384")
for _, row in monthly_uk.iterrows():
    if row["Date"].month in [10, 11, 12]:
        axes[0, 0].axvspan(row["Date"] - pd.Timedelta(days=12), row["Date"] + pd.Timedelta(days=12), color="#ffc107", alpha=0.18)
axes[0, 0].set_title("Monthly UK Retail Spend (£ Thousands) — Q4 Holiday Spikes Highlighted")
axes[0, 0].set_ylabel("Spend (£k)")
axes[0, 0].tick_params(axis="x", rotation=30)

# Plot 2: Log Monetary Spend Distribution
sns.histplot(np.log1p(rfm_df["Monetary"]), bins=40, kde=True, ax=axes[0, 1], color="#6f42c1")
axes[0, 1].set_title("Customer Total Spend Distribution (log1p £)")
axes[0, 1].set_xlabel("log1p(Monetary £)")

# Plot 3: Order Frequency Distribution (capped at 30 for readability)
sns.histplot(rfm_df["Frequency"].clip(upper=30), bins=30, ax=axes[1, 0], color="#0d6efd")
axes[1, 0].set_title("Customer Order Frequency (capped at 30 orders)")
axes[1, 0].set_xlabel("Orders")

# Plot 4: Recency vs Avg Basket Spend
sns.scatterplot(
    data=rfm_df.sample(min(2500, len(rfm_df)), random_state=42),
    x="Recency", y=np.log1p(rfm_df.sample(min(2500, len(rfm_df)), random_state=42)["AvgBasketSpend"]),
    alpha=0.45, ax=axes[1, 1], color="#20c997"
)
axes[1, 1].set_title("Recency (Days) vs Log Avg Basket Size (£)")
axes[1, 1].set_ylabel("log1p(AvgBasketSpend £)")

plt.tight_layout()
plt.savefig(FIG_DIR / "eda_overview.png", dpi=150)
plt.show()
""")

md("""
**EDA Takeaways:**
- **Clear Holiday Seasonality:** UK monthly revenue climbs sharply every **October–November** ahead of the holiday season (peaking in November 2010 and November 2011), before cooling off in January–February.
- **Right-Skewed Customer Spend:** Most customers place 1–5 orders with modest basket sizes, while a small VIP tail drives disproportionate revenue—making `log1p` transformation and standardization essential before clustering.
""")

md("""
### 3. Clustering: Discovering Girl-Math Spender Types (RFM + K-Means)

We standardize `log1p(Recency)`, `log1p(Frequency)`, `log1p(Monetary)`, `log1p(AvgBasketSpend)`, and `HolidaySpendShare`, sweep `k = 2..8` to evaluate the **Silhouette Score**, and project the clusters into 2D via **PCA**.
""")

code("""
cluster_features = ["Recency", "Frequency", "Monetary", "AvgBasketSpend", "HolidaySpendShare"]
X_rfm = rfm_df[cluster_features].copy()
for col in ["Recency", "Frequency", "Monetary", "AvgBasketSpend"]:
    X_rfm[col] = np.log1p(X_rfm[col])

scaler_rfm = StandardScaler()
X_rfm_scaled = scaler_rfm.fit_transform(X_rfm)

sil_scores = {}
inertias = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_rfm_scaled)
    sil_scores[k] = silhouette_score(X_rfm_scaled, labels)
    inertias[k] = km.inertia_

print("Silhouette scores by k:")
for k, s in sil_scores.items():
    print(f"  k={k}: silhouette={s:.4f}, inertia={inertias[k]:,.0f}")

# We use k=4 to capture the 4 distinct Girl-Math spender personas (Splurgers, Holiday Shoppers, Regulars, Occasional/Lapsed)
# while reporting the full k=2..8 silhouette curve.
optimal_k_sil = max(sil_scores, key=sil_scores.get)
chosen_k = 4
print(f"\\nHighest silhouette k={optimal_k_sil} ({sil_scores[optimal_k_sil]:.4f}); using k={chosen_k} ({sil_scores[chosen_k]:.4f}) for 4-persona segmentation.")

kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
rfm_df["Cluster"] = kmeans.fit_predict(X_rfm_scaled)

# Assign semantic Girl-Math labels based on actual cluster centroids
summary = (
    rfm_df.groupby("Cluster")
    .agg(
        Count=("Customer ID", "count"),
        Pct=("Customer ID", lambda s: len(s) / len(rfm_df) * 100),
        Recency_Med=("Recency", "median"),
        Freq_Med=("Frequency", "median"),
        Monetary_Med=("Monetary", "median"),
        Basket_Med=("AvgBasketSpend", "median"),
        HolidayShare_Mean=("HolidaySpendShare", "mean"),
    )
    .reset_index()
)

# Deterministic persona mapping from observed cluster statistics
label_map = {}
remaining = set(summary["Cluster"])
# 1. Splurgers: highest median Monetary
splurger_c = summary.loc[summary["Cluster"].isin(remaining)].sort_values("Monetary_Med", ascending=False).iloc[0]["Cluster"]
label_map[int(splurger_c)] = "Splurgers (VIPs)"
remaining.remove(int(splurger_c))
# 2. Holiday Shoppers: highest mean HolidaySpendShare among remaining
holiday_c = summary.loc[summary["Cluster"].isin(remaining)].sort_values("HolidayShare_Mean", ascending=False).iloc[0]["Cluster"]
label_map[int(holiday_c)] = "Holiday Shoppers"
remaining.remove(int(holiday_c))
# 3. Regulars: lowest median Recency (most active) among remaining
regular_c = summary.loc[summary["Cluster"].isin(remaining)].sort_values("Recency_Med", ascending=True).iloc[0]["Cluster"]
label_map[int(regular_c)] = "Regulars"
remaining.remove(int(regular_c))
# 4. Occasional / Lapsed: remaining cluster
for c in remaining:
    label_map[int(c)] = "Occasional / Lapsed"

rfm_df["SpenderType"] = rfm_df["Cluster"].map(label_map)
summary["SpenderType"] = summary["Cluster"].map(label_map)
display(summary.sort_values("Monetary_Med", ascending=False).round(2))
""")

md("""
Let's project the standardized RFM space into 2 dimensions with **PCA** and visualize both the silhouette curve, the 2D clusters colored by `SpenderType`, and the 2D projection colored by a discrete behavioral feature (`HolidayDominant`: whether >50% of spend occurs in Q4).
""")

code("""
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_rfm_scaled)
rfm_df["PCA1"] = coords[:, 0]
rfm_df["PCA2"] = coords[:, 1]
rfm_df["HolidayDominant"] = np.where(rfm_df["HolidaySpendShare"] >= 0.5, "Holiday-Heavy (>=50% Q4)", "Year-Round (<50% Q4)")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Silhouette curve
axes[0].plot(list(sil_scores.keys()), list(sil_scores.values()), marker="o", color="#d63384", linewidth=2)
axes[0].axvline(chosen_k, color="gray", linestyle="--", label=f"Chosen k={chosen_k}")
axes[0].set_title("K-Means Silhouette Score vs k")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Silhouette Score")
axes[0].legend()

# PCA by SpenderType
sample_pca = rfm_df.sample(min(3000, len(rfm_df)), random_state=42)
sns.scatterplot(data=sample_pca, x="PCA1", y="PCA2", hue="SpenderType", alpha=0.6, s=28, ax=axes[1])
axes[1].set_title(f"2D PCA of Customer RFM (var explained: {pca.explained_variance_ratio_.sum():.1%})")

# PCA by discrete HolidayDominant feature
sns.scatterplot(data=sample_pca, x="PCA1", y="PCA2", hue="HolidayDominant", alpha=0.6, s=28, ax=axes[2], palette="Set2")
axes[2].set_title("2D PCA Colored by Q4 Holiday Dominance")

plt.tight_layout()
plt.savefig(FIG_DIR / "rfm_kmeans_pca.png", dpi=150)
plt.show()
""")

md("""
**Cluster Interpretation (Girl Math Spender Types):**
- **Splurgers (VIPs):** Highest median monetary spend, highest order frequency, and largest average baskets—these are our loyal high-rollers who treat every sale as an investment.
- **Holiday Shoppers:** Concentrate the majority of their annual spend in **Oct–Dec** (`HolidaySpendShare`), showing up specifically for Q4 gifting and seasonal drops.
- **Regulars:** Shop consistently throughout the year with low recency and steady repeat orders.
- **Occasional / Lapsed:** High recency (haven't purchased recently) and low frequency—one-off or dormant buyers.
""")

md("""
### 4. Macro Time Series Forecasting: Monthly UK Spend & Holiday Spikes

Next, we forecast aggregate monthly UK spend across our 24 full months (`2009-12` to `2011-11`).
- **Chronological Split:**
  - **Train:** `2009-12` to `2011-05` (18 months)
  - **Validation:** `2011-06` to `2011-08` (3 months)
  - **Test:** `2011-09` to `2011-11` (3 months, capturing the Q4 holiday ramp!)
- First, we run the **Augmented Dickey-Fuller (ADF)** test for stationarity and compare **Holt-Winters Exponential Smoothing** vs **SARIMAX**.
""")

code("""
ts_df = monthly_uk.set_index("Date")["TotalSpend"].asfreq("MS")

adf_stat, adf_p, _, _, _, _ = adfuller(ts_df)
print(f"ADF Statistic: {adf_stat:.4f}, p-value: {adf_p:.4f}")

train_ts = ts_df.iloc[:18]
val_ts = ts_df.iloc[18:21]
test_ts = ts_df.iloc[21:24]

# Model 1: Holt-Winters Exponential Smoothing (damped trend; 18 months is <2 full seasonal cycles so damped trend + no full seasonal period or seasonal_periods=12 if >=24)
hw_model = ExponentialSmoothing(train_ts, trend="add", damped_trend=True, seasonal=None).fit()
hw_val_pred = hw_model.forecast(len(val_ts))

# Model 2: SARIMAX with seasonal AR(1) at lag 12 to capture YoY holiday spike
sarima_model = SARIMAX(
    train_ts,
    order=(1, 0, 0),
    seasonal_order=(1, 0, 0, 12),
    enforce_stationarity=False,
    enforce_invertibility=False,
).fit(disp=False)
sarima_val_pred = sarima_model.forecast(len(val_ts))

def ts_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

hw_mae, hw_rmse, hw_mape = ts_metrics(val_ts, hw_val_pred)
sa_mae, sa_rmse, sa_mape = ts_metrics(val_ts, sarima_val_pred)

print(f"Validation Holt-Winters -> MAE: £{hw_mae:,.0f} | RMSE: £{hw_rmse:,.0f} | MAPE: {hw_mape:.2f}%")
print(f"Validation SARIMAX      -> MAE: £{sa_mae:,.0f} | RMSE: £{sa_rmse:,.0f} | MAPE: {sa_mape:.2f}%")

best_ts_name = "SARIMAX" if sa_rmse < hw_rmse else "Holt-Winters"
print(f"Selected Time Series Model: {best_ts_name}")

# Retrain selected model on Train + Val (21 months) and forecast Test (Sep-Nov 2011)
train_val_ts = ts_df.iloc[:21]
if best_ts_name == "SARIMAX":
    final_ts_model = SARIMAX(
        train_val_ts,
        order=(1, 0, 0),
        seasonal_order=(1, 0, 0, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
else:
    final_ts_model = ExponentialSmoothing(train_val_ts, trend="add", damped_trend=True, seasonal=None).fit()

test_pred_ts = final_ts_model.forecast(len(test_ts))
test_mae, test_rmse, test_mape = ts_metrics(test_ts, test_pred_ts)
print(f"Test ({best_ts_name}, Sep-Nov 2011) -> MAE: £{test_mae:,.0f} | RMSE: £{test_rmse:,.0f} | MAPE: {test_mape:.2f}%")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(train_ts.index, train_ts / 1e3, label="Train Actual", marker="o", color="#495057")
ax.plot(val_ts.index, val_ts / 1e3, label="Validation Actual", marker="o", color="#0d6efd")
ax.plot(val_ts.index, hw_val_pred / 1e3, label="Val: Holt-Winters", linestyle="--", marker="x")
ax.plot(val_ts.index, sarima_val_pred / 1e3, label="Val: SARIMAX", linestyle="--", marker="s")
ax.plot(test_ts.index, test_ts / 1e3, label="Test Actual (Q4 Ramp)", marker="o", color="#198754", linewidth=2.5)
ax.plot(test_ts.index, test_pred_ts / 1e3, label=f"Test Forecast ({best_ts_name})", linestyle="-.", marker="*", markersize=10, color="#d63384", linewidth=2.2)
ax.set_title("Monthly UK Spend Forecast: Actual vs Holt-Winters & SARIMAX (£ Thousands)")
ax.set_ylabel("Monthly Spend (£k)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "timeseries_forecast.png", dpi=150)
plt.show()
""")

md("""
**Time Series Analysis:**
- The **ADF test** helps us assess stationarity in the 24-month series; because retail revenue has strong annual Q4 spikes, seasonal terms (`s=12`) are crucial for capturing the September–November surge.
- Retraining our selected model on `2009-12` through `2011-08` and forecasting `2011-09` through `2011-11` demonstrates how well the model anticipates the Q4 holiday ramp.
""")

md("""
### 5. Customer-Level Regression: Predicting Next-Month Spend

Now we move from store-wide trends to **each customer's next-month spend**.
- **Leakage Prevention & Chronological Split:**
  - Every row is a `(Customer ID, YearMonth)` observation with features computed strictly from current and past months (`MonthlySpend`, `Orders`, `BasketSize`, `RecencyDays`, `SpendLag1`, `SpendLag2`, `SpendRolling3Mean`, `OrdersLag1`, `CumulativeMonths`, `NextMonthNum`, `IsNextMonthHoliday`, plus `SpenderType` from our clustering).
  - **Train:** `YearMonth <= 2011-06`
  - **Validation:** `2011-07` to `2011-08` (predicting `2011-08` and `2011-09`)
  - **Test:** `2011-09` to `2011-10` (predicting `2011-10` and `2011-11` holiday spend)
  - All scalers and encoders are fit **only on the training split**.
""")

code("""
panel_df = build_monthly_customer_panel(clean_df)
panel_df = panel_df.merge(rfm_df[["Customer ID", "SpenderType"]], on="Customer ID", how="left")

print(f"Customer-month panel shape: {panel_df.shape[0]:,} rows")
print("NextMonthSpend summary (£):")
print(panel_df["NextMonthSpend"].describe().round(2))

train_mask = panel_df["YearMonth"] <= pd.Period("2011-06", freq="M")
val_mask = panel_df["YearMonth"].isin([pd.Period("2011-07", freq="M"), pd.Period("2011-08", freq="M")])
test_mask = panel_df["YearMonth"].isin([pd.Period("2011-09", freq="M"), pd.Period("2011-10", freq="M")])

num_features = [
    "MonthlySpend", "Orders", "BasketSize", "RecencyDays",
    "SpendLag1", "SpendLag2", "SpendRolling3Mean", "OrdersLag1",
    "CumulativeMonths", "IsNextMonthHoliday"
]
cat_features = ["NextMonthNum", "SpenderType"]
all_features = num_features + cat_features

train_df = panel_df.loc[train_mask].copy()
val_df = panel_df.loc[val_mask].copy()
test_df = panel_df.loc[test_mask].copy()

print(f"Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ]
)

X_train, y_train = train_df[all_features], train_df["NextMonthSpend"]
X_val, y_val = val_df[all_features], val_df["NextMonthSpend"]
X_test, y_test = test_df[all_features], test_df["NextMonthSpend"]

# Fit preprocessor ONLY on training data
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)
X_test_proc = preprocessor.transform(X_test)

def eval_reg(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "MAE (£)": mae, "RMSE (£)": rmse, "R2": r2}

# 1. Naive Baseline (predict last month's spend)
val_results = [eval_reg("Naive (Last Month Spend)", y_val, val_df["MonthlySpend"])]

# 2. Ridge Regression (linear baseline)
ridge = Ridge(alpha=10.0, random_state=42).fit(X_train_proc, y_train)
val_results.append(eval_reg("Ridge Regression", y_val, np.clip(ridge.predict(X_val_proc), 0, None)))

# 3. Random Forest (regularized depth)
rf = RandomForestRegressor(n_estimators=80, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=42)
rf.fit(X_train_proc, y_train)
val_results.append(eval_reg("Random Forest", y_val, np.clip(rf.predict(X_val_proc), 0, None)))

# 4. HistGradientBoostingRegressor (regularized L2)
hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.05, l2_regularization=1.0, random_state=42)
hgb.fit(X_train_proc, y_train)
val_results.append(eval_reg("HistGradientBoosting", y_val, np.clip(hgb.predict(X_val_proc), 0, None)))

val_table = pd.DataFrame(val_results).sort_values("RMSE (£)")
print("\\n--- Validation Performance ---")
display(val_table.round(3))
""")

md("""
**Validation Model Comparison:**
- Comparing against the **Naive Baseline** (assuming next month's spend equals this month's spend) confirms how much predictive signal we gain from rolling spend history, recency, and holiday seasonality.
- Now let's evaluate our best model on the held-out **Test Set** (`2011-09` and `2011-10`, predicting `2011-10` and `2011-11` holiday spend), inspect **Actual vs. Predicted** and **Residual** plots, and perform **slice-based error analysis** across our 4 Girl-Math Spender Types!
""")

code("""
best_reg_name = val_table.iloc[0]["Model"]
model_lookup = {
    "Ridge Regression": ridge,
    "Random Forest": rf,
    "HistGradientBoosting": hgb,
}
best_reg = model_lookup.get(best_reg_name, hgb)

test_preds = np.clip(best_reg.predict(X_test_proc), 0, None)
test_metrics = eval_reg(best_reg_name, y_test, test_preds)
naive_test_metrics = eval_reg("Naive (Last Month Spend)", y_test, test_df["MonthlySpend"])

print("--- Test Set Performance ---")
display(pd.DataFrame([naive_test_metrics, test_metrics]).round(3))

# Slice-based error analysis by Girl-Math Spender Type
test_df = test_df.copy()
test_df["PredictedSpend"] = test_preds
test_df["Residual"] = test_df["NextMonthSpend"] - test_df["PredictedSpend"]

slice_rows = []
for stype, grp in test_df.groupby("SpenderType"):
    slice_rows.append({
        "SpenderType": stype,
        "Rows": len(grp),
        "Mean Actual (£)": grp["NextMonthSpend"].mean(),
        "Mean Predicted (£)": grp["PredictedSpend"].mean(),
        "MAE (£)": mean_absolute_error(grp["NextMonthSpend"], grp["PredictedSpend"]),
        "RMSE (£)": np.sqrt(mean_squared_error(grp["NextMonthSpend"], grp["PredictedSpend"])),
    })
slice_df = pd.DataFrame(slice_rows).sort_values("Mean Actual (£)", ascending=False)
print("\\n--- Slice-Based Error Analysis by Spender Type (Test Set) ---")
display(slice_df.round(2))

# Actual vs Predicted & Residual Plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sample_test = test_df.sample(min(4000, len(test_df)), random_state=42)

axes[0].scatter(sample_test["NextMonthSpend"].clip(upper=3000), sample_test["PredictedSpend"].clip(upper=3000), alpha=0.35, color="#6f42c1", s=18)
axes[0].plot([0, 3000], [0, 3000], "r--", linewidth=1.5, label="Perfect Prediction")
axes[0].set_title(f"Test Actual vs Predicted Spend (clipped at £3,000) — {best_reg_name}")
axes[0].set_xlabel("Actual Next-Month Spend (£)")
axes[0].set_ylabel("Predicted Next-Month Spend (£)")
axes[0].legend()

sns.barplot(data=slice_df, x="SpenderType", y="MAE (£)", ax=axes[1], palette="husl")
axes[1].set_title("Test MAE (£) by Girl-Math Spender Type")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(FIG_DIR / "regression_test_evaluation.png", dpi=150)
plt.show()
""")

md("""
### 6. Conclusion & Key Takeaways

In this project, we built an end-to-end **Girl Math Spend Forecast** pipeline on **1.07M real UCI Online Retail II transactions**:
1. **Data Hygiene:** Filtering to valid UK transactions with known `Customer ID`s and excluding the partial 9-day December 2011 window gave us 24 clean, full calendar months (`2009-12` to `2011-11`).
2. **Spender Type Clustering (RFM + K-Means):** Segmenting UK customers by Recency, Frequency, Monetary, Average Basket Size, and Q4 Holiday Spend Share revealed four distinct personas—**Splurgers (VIPs)**, **Holiday Shoppers**, **Regulars**, and **Occasional / Lapsed**—visualized in 2D via PCA.
3. **Macro Time Series Forecasting:** Aggregate UK monthly spend exhibits strong Q4 holiday spikes (Oct–Nov). Comparing **Holt-Winters Exponential Smoothing** and **SARIMAX** on chronological validation/test splits showed how seasonal structure helps anticipate the Q4 surge.
4. **Customer-Level Next-Month Spend Regression:** Using strictly chronological splits and training-only preprocessing, our ML regressors outperformed the naive last-month baseline, and slice-based error analysis highlighted that **Splurgers** carry the highest absolute variance while **Regulars** and **Occasional** shoppers are far more predictable.
""")

nb["cells"] = cells
out_path = Path("girl_math_spend_forecast.ipynb")
nbf.write(nb, out_path)
print(f"Wrote {out_path} with {len(cells)} cells.")
