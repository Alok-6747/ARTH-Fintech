#Generate Default probabilities
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import expit

rng = np.random.default_rng(42)

df = pd.read_csv(
    "data/processed/customers_analysed.csv"
)

# Use original synthetic records as simulation ground truth
truth = pd.read_csv("data/raw/customers.csv")

truth = truth.set_index("customer_id").loc[
    df["customer_id"]
].reset_index()

profit = (
    truth["monthly_revenue"]
    - truth["operating_expenses"]
)

r = truth["annual_interest_rate"] / 12
n = truth["loan_tenure"]
p = truth["requested_loan"]

emi = p * r * (1+r)**n / ((1+r)**n - 1)

dscr = profit / (truth["existing_emi"] + emi)

debt = truth["existing_emi"] / profit

coverage = (
    truth["cash_reserves"]
    / truth["operating_expenses"]
)

risk = (
    -2.5
    + 2.0 * (1 - np.clip(dscr, 0, 3))
    + 1.5 * debt
    + 0.35 * truth["past_late_payments"]
    - 0.015 * (truth["credit_score"] - 700)
    - 0.4 * coverage
    - 0.04 * truth["business_age"]
)

# Introduce unobserved risk factors
risk += rng.normal(0, 0.7, len(df))

# Convert risk scores into probabilities
pd_simulated = expit(risk)

# Generate binary default outcomes
df["default"] = rng.binomial(1, pd_simulated)

print("Default distribution:")
print(df["default"].value_counts())

print("\nDefault rate:")
print(df["default"].mean() * 100, "%")

#ANALYZE DEFAULT OUTCOMES#
summary = df.groupby("default")[
    [
        "credit_score",
        "dscr_proxy",
        "debt_burden",
        "profit_margin",
        "past_late_payments",
        "reserve_coverage"
    ]
].mean()

print("\nDefaulter vs Non-defaulter:")
print(summary.round(3))

print("\nDefault rate by business type:")

print(
    df.groupby("business_type")["default"]
    .mean()
    .mul(100)
    .round(2)
)

#VISUALIZE SIMULATED CREDIT RISK#
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(
    pd_simulated,
    bins=50,
    edgecolor="black"
)

axes[0].set_title("Default Probability Distribution")
axes[0].set_xlabel("Probability of Default")
axes[0].set_ylabel("Customers")

df["default"].value_counts().sort_index().plot(
    kind="bar",
    ax=axes[1],
    edgecolor="black"
)

axes[1].set_title("Simulated Default Outcomes")
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(
    ["Non-default", "Default"],
    rotation=0
)

plt.tight_layout()

plt.savefig(
    "reports/eda/default_analysis.png",
    dpi=300
)

plt.show()

#SAVE ML-READY DATASET#
# Remove diagnostic columns unavailable in real lending
df = df.drop(
    columns=[
        "revenue_corrected",
        "revenue_outlier",
        "risk_category"
    ],
    errors="ignore"
)

df.to_csv(
    "data/processed/customers_ml_ready.csv",
    index=False
)

print("\nFinal shape:", df.shape)
print("ML dataset saved successfully.")

