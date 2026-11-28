import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)

df = pd.read_csv("data/raw/customers.csv")

# Introduce missing values
for col in ["monthly_revenue", "credit_score",
            "cash_reserves"]:
    idx = rng.choice(df.index, 200, replace=False)
    df.loc[idx, col] = np.nan

# Introduce extreme revenue values
idx = rng.choice(df.index, 50, replace=False)
df.loc[idx, "monthly_revenue"] *= 10

# Introduce duplicate records
df = pd.concat([
    df, df.sample(100, random_state=42)
], ignore_index=True)

df.to_csv("data/raw/customers_dirty.csv", index=False)

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates().copy()

# Identify extreme revenue values using IQR
q1 = df["monthly_revenue"].quantile(0.25)
q3 = df["monthly_revenue"].quantile(0.75)

iqr = q3 - q1
upper = q3 + 1.5 * iqr

df["revenue_outlier"] = (
    df["monthly_revenue"] > upper
).astype(int)

# Recover known corrupted revenue values
original = pd.read_csv("data/raw/customers.csv")
original = original.set_index("customer_id")

reference_revenue = df["customer_id"].map(
    original["monthly_revenue"]
)

corrupted = (
    df["monthly_revenue"] >
    reference_revenue * 5
)

df["revenue_corrected"] = corrupted.astype(int)

df.loc[corrupted, "monthly_revenue"] = (
    reference_revenue[corrupted]
)

print("Corrected records:", corrupted.sum())

# Preserve missing-value indicators
for col in ["monthly_revenue", "credit_score",
            "cash_reserves"]:
    df[col + "_missing"] = df[col].isna().astype(int)

print("\nRevenue outliers:", df["revenue_outlier"].sum())
print("\nRemaining duplicates:", df.duplicated().sum())

df["operating_profit"] = (
    df["monthly_revenue"] - df["operating_expenses"]
)

df["profit_margin"] = (
    df["operating_profit"] / df["monthly_revenue"]
)

df["debt_burden"] = (
    df["existing_emi"] /
    df["operating_profit"].where(df["operating_profit"] > 0)
)

df["monthly_surplus"] = (
    df["operating_profit"] - df["existing_emi"]
)

df["reserve_coverage"] = (
    df["cash_reserves"] / df["operating_expenses"]
)

df["loan_to_annual_revenue"] = (
    df["requested_loan"] / (12 * df["monthly_revenue"])
)

# Calculate proposed loan EMI
r = df["annual_interest_rate"] / 12
n = df["loan_tenure"]
p = df["requested_loan"]

df["proposed_emi"] = (
    p * r * (1 + r)**n / ((1 + r)**n - 1)
)

df["total_monthly_emi"] = (
    df["existing_emi"] + df["proposed_emi"]
)

df["dscr_proxy"] = (
    df["operating_profit"] / df["total_monthly_emi"]
)

df["post_loan_surplus"] = (
    df["operating_profit"] - df["total_monthly_emi"]
)

Path("data/processed").mkdir(
    parents=True, exist_ok=True
)

df.round(4).to_csv(
    "data/processed/customers_processed.csv",
    index=False
)

print("\nFinal shape:", df.shape)
print(df.head().to_string())