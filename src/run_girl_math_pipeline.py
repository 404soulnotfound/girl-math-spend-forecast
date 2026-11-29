"""End-to-end Girl Math: Spend Forecast with Time Series and Clustering pipeline.

Runs on UCI Online Retail II (data/online_retail_II.pkl), producing:
  - Cleaning & schema audit
  - RFM + K-Means Spender Type clustering + 2D PCA
    * LEAKAGE FIX: K-Means fitted ONLY on train-window customers (transactions <= 2011-06);
      val/test customers are assigned to the nearest centroid without influencing cluster positions.
  - Macro Monthly UK Spend Time Series Forecasting (Holt-Winters & Seasonal AR-Ridge)
  - Micro Customer Next-Month Spend Regression (Naive, Ridge, Poly2+Ridge, Log-Target Ridge)
  - Figures in outputs/figures/ and metrics in outputs/metrics_summary.json
"""

from pathlib import Path
import json
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from girl_math_pipeline import (
    load_raw_data,
    clean_uk_transactions,
    build_rfm_features,
    build_monthly_customer_panel,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="husl")


def fit_kmeans(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 200, random_state: int = 42) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized K-Means++ clustering returning (labels, centers, inertia)."""
    rng = np.random.default_rng(random_state)
    best_labels = None
    best_centers = None
    best_inertia = np.inf
    n = X.shape[0]

    for _ in range(n_init):
        # K-Means++ initialization
        centers = np.empty((k, X.shape[1]), dtype=float)
        centers[0] = X[rng.integers(0, n)]
        dist_sq = np.sum((X - centers[0]) ** 2, axis=1)
        for c in range(1, k):
            probs = dist_sq / dist_sq.sum()
            idx = rng.choice(n, p=probs)
            centers[c] = X[idx]
            new_dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
            dist_sq = np.minimum(dist_sq, new_dist_sq)

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = X[mask].mean(axis=0)
        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_inertia


def assign_clusters(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each row in X to the nearest centroid (no refitting)."""
    dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dists, axis=1)


def fit_pca_2d(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact 2D PCA via SVD on centered features."""
    X_c = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(X_c, full_matrices=False)
    coords = X_c @ vt[:2].T
    var_explained = float(np.sum(s[:2] ** 2) / np.sum(s ** 2))
    return coords, var_explained


def fit_damped_holt_winters(y: np.ndarray, horizon: int) -> np.ndarray:
    """Fit damped additive trend exponential smoothing via SSE minimization."""
    y = np.asarray(y, dtype=float)

    def sse(params):
        alpha, beta, phi = params
        if not (0.01 <= alpha <= 0.99 and 0.0 <= beta <= 0.99 and 0.5 <= phi <= 1.0):
            return 1e18
        level = y[0]
        trend = y[1] - y[0] if len(y) > 1 else 0.0
        err = 0.0
        for t in range(1, len(y)):
            pred = level + phi * trend
            err += (y[t] - pred) ** 2
            new_level = alpha * y[t] + (1 - alpha) * pred
            trend = beta * (new_level - level) + (1 - beta) * phi * trend
            level = new_level
        return err

    res = minimize(sse, x0=[0.4, 0.1, 0.9], method="Nelder-Mead")
    alpha, beta, phi = res.x
    level = y[0]
    trend = y[1] - y[0] if len(y) > 1 else 0.0
    for t in range(1, len(y)):
        pred = level + phi * trend
        new_level = alpha * y[t] + (1 - alpha) * pred
        trend = beta * (new_level - level) + (1 - beta) * phi * trend
        level = new_level

    forecasts = []
    phi_sum = 0.0
    for h in range(1, horizon + 1):
        phi_sum += phi**h
        forecasts.append(level + phi_sum * trend)
    return np.array(forecasts)


def make_ts_features(series: pd.Series) -> pd.DataFrame:
    """Build lagged + seasonal (Q4 holiday & month sin/cos) features for macro TS."""
    df_ts = pd.DataFrame({"y": series.values}, index=series.index)
    df_ts["lag1"] = df_ts["y"].shift(1)
    df_ts["lag12"] = df_ts["y"].shift(12)
    df_ts["t"] = np.arange(len(df_ts))
    month = df_ts.index.month
    df_ts["is_q4"] = month.isin([10, 11, 12]).astype(int)
    df_ts["sin12"] = np.sin(2 * np.pi * month / 12.0)
    df_ts["cos12"] = np.cos(2 * np.pi * month / 12.0)
    return df_ts


def ts_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def eval_reg(name: str, y_true, y_pred) -> dict:
    return {
        "Model": name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    print("1. Loading and cleaning UCI Online Retail II...")
    raw_df = load_raw_data()
    clean_df, audit = clean_uk_transactions(raw_df)
    print("   Audit:", audit)

    # Macro monthly aggregation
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

    # Figure 1: EDA Overview (built before clustering split)
    rfm_eda = build_rfm_features(clean_df)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(monthly_uk["Date"], monthly_uk["TotalSpend"] / 1e3, marker="o", linewidth=2.2, color="#d63384")
    for _, row in monthly_uk.iterrows():
        if row["Date"].month in [10, 11, 12]:
            axes[0, 0].axvspan(row["Date"] - pd.Timedelta(days=12), row["Date"] + pd.Timedelta(days=12), color="#ffc107", alpha=0.18)
    axes[0, 0].set_title("Monthly UK Retail Spend (£ Thousands) — Q4 Holiday Spikes Highlighted")
    axes[0, 0].set_ylabel("Spend (£k)")
    axes[0, 0].tick_params(axis="x", rotation=30)
    sns.histplot(np.log1p(rfm_eda["Monetary"]), bins=40, kde=True, ax=axes[0, 1], color="#6f42c1")
    axes[0, 1].set_title("Customer Total Spend Distribution (log1p £)")
    axes[0, 1].set_xlabel("log1p(Monetary £)")
    sns.histplot(rfm_eda["Frequency"].clip(upper=30), bins=30, ax=axes[1, 0], color="#0d6efd")
    axes[1, 0].set_title("Customer Order Frequency (capped at 30 orders)")
    axes[1, 0].set_xlabel("Orders")
    samp_eda = rfm_eda.sample(min(2500, len(rfm_eda)), random_state=42)
    sns.scatterplot(x=samp_eda["Recency"], y=np.log1p(samp_eda["AvgBasketSpend"]), alpha=0.45, ax=axes[1, 1], color="#20c997")
    axes[1, 1].set_title("Recency (Days) vs Log Avg Basket Size (£)")
    axes[1, 1].set_ylabel("log1p(AvgBasketSpend £)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_overview.png", dpi=150)
    plt.close(fig)
    del rfm_eda

    # ── LEAKAGE FIX: fit K-Means ONLY on train-window customers ──────────────
    # Training window: transactions up to and including 2011-06
    TRAIN_CUTOFF = pd.Period("2011-06", freq="M")
    train_clean_df = clean_df[clean_df["YearMonth"] <= TRAIN_CUTOFF]
    rfm_train = build_rfm_features(train_clean_df)
    # Full-history RFM for visualization & slice analysis after label assignment
    rfm_df = build_rfm_features(clean_df)
    print(f"2. RFM: {len(rfm_train):,} train-window customers | {len(rfm_df):,} all-time customers.")

    cluster_features = ["Recency", "Frequency", "Monetary", "AvgBasketSpend", "HolidaySpendShare"]

    # Fit scaler + K-Means on TRAIN customers only
    X_train_rfm = rfm_train[cluster_features].copy()
    for col in ["Recency", "Frequency", "Monetary", "AvgBasketSpend"]:
        X_train_rfm[col] = np.log1p(X_train_rfm[col])
    scaler_rfm = StandardScaler()
    X_train_rfm_scaled = scaler_rfm.fit_transform(X_train_rfm)

    sil_scores = {}
    for k in range(2, 9):
        labels_k, centers_k, _ = fit_kmeans(X_train_rfm_scaled, k=k, n_init=10, random_state=42)
        sil_scores[k] = float(silhouette_score(X_train_rfm_scaled, labels_k))

    chosen_k = 4
    train_labels, km_centers, _ = fit_kmeans(X_train_rfm_scaled, k=chosen_k, n_init=10, random_state=42)
    rfm_train = rfm_train.copy()
    rfm_train["Cluster"] = train_labels

    # Assign ALL customers via nearest centroid (val/test customers not used in fit)
    X_all_rfm = rfm_df[cluster_features].copy()
    for col in ["Recency", "Frequency", "Monetary", "AvgBasketSpend"]:
        X_all_rfm[col] = np.log1p(X_all_rfm[col])
    X_all_rfm_scaled = scaler_rfm.transform(X_all_rfm)   # transform only, not fit
    rfm_df["Cluster"] = assign_clusters(X_all_rfm_scaled, km_centers)
    # ─────────────────────────────────────────────────────────────────────────

    # Determine semantic labels from TRAIN cluster centroids
    summary = (
        rfm_train.groupby("Cluster")
        .agg(
            Count=("Customer ID", "count"),
            Pct=("Customer ID", lambda s: len(s) / len(rfm_train) * 100),
            Recency_Med=("Recency", "median"),
            Freq_Med=("Frequency", "median"),
            Monetary_Med=("Monetary", "median"),
            Basket_Med=("AvgBasketSpend", "median"),
            HolidayShare_Mean=("HolidaySpendShare", "mean"),
        )
        .reset_index()
    )

    label_map = {}
    remaining = set(summary["Cluster"].astype(int))
    splurger_c = int(summary.loc[summary["Cluster"].isin(remaining)].sort_values("Monetary_Med", ascending=False).iloc[0]["Cluster"])
    label_map[splurger_c] = "Splurgers (VIPs)"
    remaining.remove(splurger_c)

    holiday_c = int(summary.loc[summary["Cluster"].isin(remaining)].sort_values("HolidayShare_Mean", ascending=False).iloc[0]["Cluster"])
    label_map[holiday_c] = "Holiday Shoppers"
    remaining.remove(holiday_c)

    regular_c = int(summary.loc[summary["Cluster"].isin(remaining)].sort_values("Recency_Med", ascending=True).iloc[0]["Cluster"])
    label_map[regular_c] = "Regulars"
    remaining.remove(regular_c)

    for c in remaining:
        label_map[c] = "Occasional / Lapsed"

    rfm_df["SpenderType"] = rfm_df["Cluster"].map(label_map)
    summary["SpenderType"] = summary["Cluster"].map(label_map)
    summary = summary.sort_values("Monetary_Med", ascending=False)
    summary.to_csv(OUT_DIR / "spender_types.csv", index=False)
    print("3. Spender Types summary:\n", summary.round(2).to_string(index=False))

    # Figure 2: Silhouette + 2D PCA (project all customers via same SVD)
    coords, pca_var = fit_pca_2d(X_all_rfm_scaled)
    rfm_df["PCA1"] = coords[:, 0]
    rfm_df["PCA2"] = coords[:, 1]
    rfm_df["HolidayDominant"] = np.where(rfm_df["HolidaySpendShare"] >= 0.5, "Holiday-Heavy (>=50% Q4)", "Year-Round (<50% Q4)")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].plot(list(sil_scores.keys()), list(sil_scores.values()), marker="o", color="#d63384", linewidth=2)
    axes[0].axvline(chosen_k, color="gray", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[0].set_title("K-Means Silhouette Score vs k")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend()

    sample_pca = rfm_df.sample(min(3000, len(rfm_df)), random_state=42)
    sns.scatterplot(data=sample_pca, x="PCA1", y="PCA2", hue="SpenderType", alpha=0.6, s=28, ax=axes[1])
    axes[1].set_title(f"2D PCA of Customer RFM (var: {pca_var:.1%})")

    sns.scatterplot(data=sample_pca, x="PCA1", y="PCA2", hue="HolidayDominant", alpha=0.6, s=28, ax=axes[2], palette="Set2")
    axes[2].set_title("2D PCA Colored by Q4 Holiday Dominance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rfm_kmeans_pca.png", dpi=150)
    plt.close(fig)

    # 4. Time Series Forecasting (24 months: 18 Train, 3 Val, 3 Test)
    ts_series = monthly_uk.set_index("Date")["TotalSpend"].asfreq("MS")
    train_ts = ts_series.iloc[:18]
    val_ts = ts_series.iloc[18:21]
    test_ts = ts_series.iloc[21:24]

    hw_val_pred = fit_damped_holt_winters(train_ts.values, len(val_ts))

    # Seasonal AR + Holiday Ridge (fit on months 12..17 so lag12 is available, or use lag1 + Q4 + Fourier)
    ts_feat = make_ts_features(ts_series)
    ts_cols = ["lag1", "t", "is_q4", "sin12", "cos12"]
    ts_train_df = ts_feat.iloc[1:18]
    ts_val_df = ts_feat.iloc[18:21]
    ts_scaler = StandardScaler()
    ts_ridge = Ridge(alpha=2.0).fit(ts_scaler.fit_transform(ts_train_df[ts_cols]), ts_train_df["y"])

    # Recursive 3-step forecast for validation
    sar_val_pred = []
    prev_y = train_ts.iloc[-1]
    for i in range(len(ts_val_df)):
        row = ts_val_df.iloc[i][ts_cols].copy()
        row["lag1"] = prev_y
        pred = float(ts_ridge.predict(ts_scaler.transform(pd.DataFrame([row])))[0])
        sar_val_pred.append(pred)
        prev_y = pred
    sar_val_pred = np.array(sar_val_pred)

    hw_val_m = ts_metrics(val_ts.values, hw_val_pred)
    sar_val_m = ts_metrics(val_ts.values, sar_val_pred)
    best_ts_name = "Seasonal-Ridge" if sar_val_m["RMSE"] < hw_val_m["RMSE"] else "Holt-Winters"

    # Retrain on Train+Val (21 months) and forecast Test (Sep-Nov 2011)
    train_val_ts = ts_series.iloc[:21]
    if best_ts_name == "Seasonal-Ridge":
        ts_tv_df = ts_feat.iloc[1:21]
        ts_test_df = ts_feat.iloc[21:24]
        ts_scaler2 = StandardScaler()
        ts_ridge2 = Ridge(alpha=2.0).fit(ts_scaler2.fit_transform(ts_tv_df[ts_cols]), ts_tv_df["y"])
        test_pred_ts = []
        prev_y = train_val_ts.iloc[-1]
        for i in range(len(ts_test_df)):
            row = ts_test_df.iloc[i][ts_cols].copy()
            row["lag1"] = prev_y
            pred = float(ts_ridge2.predict(ts_scaler2.transform(pd.DataFrame([row])))[0])
            test_pred_ts.append(pred)
            prev_y = pred
        test_pred_ts = np.array(test_pred_ts)
    else:
        test_pred_ts = fit_damped_holt_winters(train_val_ts.values, len(test_ts))

    test_ts_m = ts_metrics(test_ts.values, test_pred_ts)
    print(f"4. Time Series -> Val HW RMSE: £{hw_val_m['RMSE']:,.0f}, Val Seasonal-Ridge RMSE: £{sar_val_m['RMSE']:,.0f}")
    print(f"   Selected: {best_ts_name} | Test (Sep-Nov 2011) MAE: £{test_ts_m['MAE']:,.0f}, RMSE: £{test_ts_m['RMSE']:,.0f}, MAPE: {test_ts_m['MAPE_pct']:.2f}%")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_ts.index, train_ts / 1e3, label="Train Actual", marker="o", color="#495057")
    ax.plot(val_ts.index, val_ts / 1e3, label="Validation Actual", marker="o", color="#0d6efd")
    ax.plot(val_ts.index, hw_val_pred / 1e3, label="Val: Holt-Winters", linestyle="--", marker="x")
    ax.plot(val_ts.index, sar_val_pred / 1e3, label="Val: Seasonal-Ridge", linestyle="--", marker="s")
    ax.plot(test_ts.index, test_ts / 1e3, label="Test Actual (Q4 Ramp)", marker="o", color="#198754", linewidth=2.5)
    ax.plot(test_ts.index, test_pred_ts / 1e3, label=f"Test Forecast ({best_ts_name})", linestyle="-.", marker="*", markersize=10, color="#d63384", linewidth=2.2)
    ax.set_title("Monthly UK Spend Forecast: Actual vs Holt-Winters & Seasonal-Ridge (£ Thousands)")
    ax.set_ylabel("Monthly Spend (£k)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "timeseries_forecast.png", dpi=150)
    plt.close(fig)

    # 5. Customer-Level Next-Month Spend Regression
    panel_df = build_monthly_customer_panel(clean_df)
    panel_df = panel_df.merge(rfm_df[["Customer ID", "SpenderType"]], on="Customer ID", how="left")

    train_mask = panel_df["YearMonth"] <= pd.Period("2011-06", freq="M")
    val_mask = panel_df["YearMonth"].isin([pd.Period("2011-07", freq="M"), pd.Period("2011-08", freq="M")])
    test_mask = panel_df["YearMonth"].isin([pd.Period("2011-09", freq="M"), pd.Period("2011-10", freq="M")])

    num_features = [
        "MonthlySpend", "Orders", "BasketSize", "RecencyDays",
        "SpendLag1", "SpendLag2", "SpendRolling3Mean", "OrdersLag1",
        "CumulativeMonths", "IsNextMonthHoliday",
    ]
    cat_features = ["NextMonthNum", "SpenderType"]
    all_features = num_features + cat_features

    train_df = panel_df.loc[train_mask].copy()
    val_df = panel_df.loc[val_mask].copy()
    test_df = panel_df.loc[test_mask].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )
    X_train_proc = preprocessor.fit_transform(train_df[all_features])
    X_val_proc = preprocessor.transform(val_df[all_features])
    X_test_proc = preprocessor.transform(test_df[all_features])
    y_train, y_val, y_test = train_df["NextMonthSpend"], val_df["NextMonthSpend"], test_df["NextMonthSpend"]

    val_results = [eval_reg("Naive (Last Month Spend)", y_val, val_df["MonthlySpend"])]
    ridge = Ridge(alpha=10.0, random_state=42).fit(X_train_proc, y_train)
    val_results.append(eval_reg("Ridge Regression", y_val, np.clip(ridge.predict(X_val_proc), 0, None)))

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_proc)
    X_val_poly = poly.transform(X_val_proc)
    X_test_poly = poly.transform(X_test_proc)
    poly_ridge = Ridge(alpha=500.0, random_state=42).fit(X_train_poly, y_train)
    val_results.append(eval_reg("Poly2 + Ridge", y_val, np.clip(poly_ridge.predict(X_val_poly), 0, None)))

    log_ridge = Ridge(alpha=20.0, random_state=42).fit(X_train_proc, np.log1p(y_train))
    val_results.append(eval_reg("Log-Target Ridge", y_val, np.clip(np.expm1(log_ridge.predict(X_val_proc)), 0, None)))

    val_table = pd.DataFrame(val_results).sort_values("RMSE")
    print("5. Validation Regression Results:\n", val_table.round(3).to_string(index=False))

    best_reg_name = val_table.iloc[0]["Model"]
    if best_reg_name == "Poly2 + Ridge":
        test_preds = np.clip(poly_ridge.predict(X_test_poly), 0, None)
    elif best_reg_name == "Log-Target Ridge":
        test_preds = np.clip(np.expm1(log_ridge.predict(X_test_proc)), 0, None)
    else:
        test_preds = np.clip(ridge.predict(X_test_proc), 0, None)
    test_metrics = eval_reg(best_reg_name, y_test, test_preds)
    naive_test_metrics = eval_reg("Naive (Last Month Spend)", y_test, test_df["MonthlySpend"])
    print("   Test Regression Results:\n", pd.DataFrame([naive_test_metrics, test_metrics]).round(3).to_string(index=False))

    test_df["PredictedSpend"] = test_preds
    slice_rows = []
    for stype, grp in test_df.groupby("SpenderType"):
        slice_rows.append({
            "SpenderType": stype,
            "Rows": int(len(grp)),
            "MeanActual": float(grp["NextMonthSpend"].mean()),
            "MeanPredicted": float(grp["PredictedSpend"].mean()),
            "MAE": float(mean_absolute_error(grp["NextMonthSpend"], grp["PredictedSpend"])),
            "RMSE": float(np.sqrt(mean_squared_error(grp["NextMonthSpend"], grp["PredictedSpend"]))),
        })
    slice_df = pd.DataFrame(slice_rows).sort_values("MeanActual", ascending=False)
    print("   Test Slice Error by SpenderType:\n", slice_df.round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample_test = test_df.sample(min(4000, len(test_df)), random_state=42)
    axes[0].scatter(sample_test["NextMonthSpend"].clip(upper=3000), sample_test["PredictedSpend"].clip(upper=3000), alpha=0.35, color="#6f42c1", s=18)
    axes[0].plot([0, 3000], [0, 3000], "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_title(f"Test Actual vs Predicted Spend (clipped £3,000) — {best_reg_name}")
    axes[0].set_xlabel("Actual Next-Month Spend (£)")
    axes[0].set_ylabel("Predicted Next-Month Spend (£)")
    axes[0].legend()

    sns.barplot(data=slice_df, x="SpenderType", y="MAE", ax=axes[1], palette="husl")
    axes[1].set_title("Test MAE (£) by Girl-Math Spender Type")
    axes[1].set_ylabel("MAE (£)")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "regression_test_evaluation.png", dpi=150)
    plt.close(fig)

    metrics_payload = {
        "audit": audit,
        "silhouette_scores": sil_scores,
        "pca_explained_variance_2d": float(pca_var),
        "spender_types": summary.to_dict(orient="records"),
        "timeseries": {
            "val_holt_winters": hw_val_m,
            "val_seasonal_ridge": sar_val_m,
            "selected_model": best_ts_name,
            "test_metrics": test_ts_m,
        },
        "regression": {
            "panel_rows": int(len(panel_df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "val_table": val_results,
            "best_model": best_reg_name,
            "test_naive": naive_test_metrics,
            "test_best": test_metrics,
            "test_slices": slice_rows,
        },
    }
    with open(OUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\nAll outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
