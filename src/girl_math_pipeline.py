"""Core data cleaning, RFM clustering, time-series, and regression utilities
for the Girl Math: Spend Forecast project (UCI Online Retail II).
"""

from pathlib import Path
import numpy as np
import pandas as pd


DATA_PKL = Path(__file__).resolve().parent.parent / "data" / "online_retail_II.pkl"
DATA_XLSX = Path(__file__).resolve().parent.parent / "data" / "online_retail_II.xlsx"


def load_raw_data() -> pd.DataFrame:
    """Load the cached pickle if present, otherwise read the Excel workbook."""
    if DATA_PKL.exists():
        return pd.read_pickle(DATA_PKL)
    xl = pd.ExcelFile(DATA_XLSX)
    df = pd.concat([pd.read_excel(xl, sheet_name=s) for s in xl.sheet_names], ignore_index=True)
    df.to_pickle(DATA_PKL)
    return df


def clean_uk_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean UCI Online Retail II transactions and filter to UK full months.

    Returns (cleaned_df, audit_stats) where audit_stats records row counts at
    each filtering stage for transparent EDA reporting.
    """
    stats = {"raw_rows": len(df)}

    # 1. Track cancellations (Invoice starting with 'C') & non-positive qty/price
    invoice_str = df["Invoice"].astype(str)
    is_cancel = invoice_str.str.startswith("C", na=False)
    stats["cancelled_rows"] = int(is_cancel.sum())
    stats["non_positive_qty_rows"] = int((df["Quantity"] <= 0).sum())
    stats["non_positive_price_rows"] = int((df["Price"] <= 0).sum())
    stats["missing_customer_id_rows"] = int(df["Customer ID"].isna().sum())
    stats["missing_description_rows"] = int(df["Description"].isna().sum())

    # 2. Keep valid positive sales with known Customer ID in the UK
    valid = (
        (~is_cancel)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & (df["Customer ID"].notna())
        & (df["Country"] == "United Kingdom")
    )
    clean = df.loc[valid].copy()
    clean["Customer ID"] = clean["Customer ID"].astype(int)
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"])
    clean["TotalSpend"] = clean["Quantity"] * clean["Price"]
    clean["YearMonth"] = clean["InvoiceDate"].dt.to_period("M")

    # 3. Exclude partial December 2011 (data ends 2011-12-09) for full-month parity
    partial_dec_mask = clean["YearMonth"] == pd.Period("2011-12", freq="M")
    stats["partial_dec_2011_rows"] = int(partial_dec_mask.sum())
    clean = clean.loc[~partial_dec_mask].copy()

    stats["clean_uk_rows"] = len(clean)
    stats["unique_uk_customers"] = int(clean["Customer ID"].nunique())
    stats["unique_uk_invoices"] = int(clean["Invoice"].nunique())
    stats["date_min"] = str(clean["InvoiceDate"].min())
    stats["date_max"] = str(clean["InvoiceDate"].max())
    return clean, stats


def build_rfm_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compute customer-level RFM + Girl-Math behavioral features."""
    snapshot_date = clean_df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Holiday months: Oct, Nov, Dec
    clean_df = clean_df.copy()
    clean_df["IsHolidayMonth"] = clean_df["InvoiceDate"].dt.month.isin([10, 11, 12])

    invoice_agg = (
        clean_df.groupby(["Customer ID", "Invoice"], as_index=False)
        .agg(
            InvoiceSpend=("TotalSpend", "sum"),
            InvoiceItems=("Quantity", "sum"),
            InvoiceDate=("InvoiceDate", "max"),
            IsHoliday=("IsHolidayMonth", "max"),
        )
    )

    rfm = (
        invoice_agg.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("InvoiceSpend", "sum"),
            AvgBasketSpend=("InvoiceSpend", "mean"),
            AvgBasketItems=("InvoiceItems", "mean"),
            HolidaySpend=("InvoiceSpend", lambda s: s[invoice_agg.loc[s.index, "IsHoliday"]].sum()),
        )
        .reset_index()
    )
    rfm["HolidaySpendShare"] = np.where(
        rfm["Monetary"] > 0, rfm["HolidaySpend"] / rfm["Monetary"], 0.0
    )
    return rfm


def build_monthly_customer_panel(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Build a dense (Customer ID, YearMonth) panel for next-month spend regression.

    Includes:
      - MonthlySpend (current month)
      - Orders (distinct invoices in month)
      - BasketSize (mean spend per order in month; 0 if no orders)
      - RecencyDays (days since last purchase as of month-end)
      - Lagged spend / orders / rolling 3-month spend
      - Target: NextMonthSpend
    """
    # Aggregate observed customer-months
    obs = (
        clean_df.groupby(["Customer ID", "YearMonth"], as_index=False)
        .agg(
            MonthlySpend=("TotalSpend", "sum"),
            Orders=("Invoice", "nunique"),
            TotalItems=("Quantity", "sum"),
            LastPurchaseDate=("InvoiceDate", "max"),
        )
    )
    obs["BasketSize"] = obs["MonthlySpend"] / obs["Orders"]

    all_months = sorted(clean_df["YearMonth"].unique())
    first_seen = obs.groupby("Customer ID")["YearMonth"].min().rename("FirstMonth")

    # Build customer x month grid from each customer's first active month onward
    records = []
    month_to_idx = {m: i for i, m in enumerate(all_months)}
    for cid, fm in first_seen.items():
        start_i = month_to_idx[fm]
        for m in all_months[start_i:]:
            records.append((cid, m))

    panel = pd.DataFrame(records, columns=["Customer ID", "YearMonth"])
    panel = panel.merge(obs, on=["Customer ID", "YearMonth"], how="left")
    panel["MonthlySpend"] = panel["MonthlySpend"].fillna(0.0)
    panel["Orders"] = panel["Orders"].fillna(0).astype(int)
    panel["TotalItems"] = panel["TotalItems"].fillna(0).astype(int)
    panel["BasketSize"] = panel["BasketSize"].fillna(0.0)

    panel = panel.sort_values(["Customer ID", "YearMonth"]).reset_index(drop=True)

    # Month-end timestamp & recency days since last purchase up to month-end
    panel["MonthEnd"] = panel["YearMonth"].dt.to_timestamp(how="end")
    panel["LastPurchaseCarry"] = panel.groupby("Customer ID")["LastPurchaseDate"].ffill()
    panel["RecencyDays"] = (panel["MonthEnd"] - panel["LastPurchaseCarry"]).dt.days.clip(lower=0)

    # Calendar & Girl-Math lag features
    g = panel.groupby("Customer ID")
    panel["SpendLag1"] = g["MonthlySpend"].shift(1).fillna(0.0)
    panel["SpendLag2"] = g["MonthlySpend"].shift(2).fillna(0.0)
    panel["SpendRolling3Mean"] = (
        g["MonthlySpend"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    panel["OrdersLag1"] = g["Orders"].shift(1).fillna(0.0)
    panel["CumulativeMonths"] = g.cumcount() + 1
    panel["MonthNum"] = panel["YearMonth"].dt.month
    panel["NextMonthNum"] = (panel["MonthNum"] % 12) + 1
    panel["IsNextMonthHoliday"] = panel["NextMonthNum"].isin([10, 11, 12]).astype(int)

    # Supervised target: next month's spend
    panel["NextMonthSpend"] = g["MonthlySpend"].shift(-1)

    # Drop the final month per customer where NextMonthSpend is unknown
    panel = panel.dropna(subset=["NextMonthSpend"]).reset_index(drop=True)
    return panel
