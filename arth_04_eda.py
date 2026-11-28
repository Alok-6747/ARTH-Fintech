import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy import stats

df = pd.read_csv(
    "data/processed/customers_processed.csv"
)

Path("reports/eda").mkdir(parents=True, exist_ok=True)

print("Dataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nStatistics:\n", df.describe().T)

df.describe().T.to_csv("reports/eda/statistics.csv")

features = [
    "monthly_revenue",
    "operating_profit",
    "profit_margin",
    "credit_score",
    "debt_burden",
    "dscr_proxy"
]

fig, axes = plt.subplots(
    2, 3, figsize=(18, 10),
    constrained_layout=True
)

for col, ax in zip(features, axes.flatten()):

    values = df[col].dropna()

    sns.histplot(
        values,
        bins=50,
        kde=True,
        ax=ax
    )

    ax.set_title(
        col.replace("_", " ").title()
    )

    ax.set_xlim(
        values.quantile(0.005),
        values.quantile(0.995)
    )

plt.savefig(
    "reports/eda/distributions.png",
    dpi=300
)

plt.show()
numeric = df.select_dtypes(include=np.number)
numeric = numeric.drop(columns=["customer_id"])
corr = numeric.corr()
corr.to_csv("reports/eda/correlation.csv")

summary = df.groupby("business_type").agg(
    customers=("customer_id", "count"),
    avg_revenue=("monthly_revenue", "mean"),
    avg_profit=("operating_profit", "mean"),
    avg_margin=("profit_margin", "mean"),
    avg_debt_burden=("debt_burden", "mean"),
    avg_dscr=("dscr_proxy", "mean"),
    avg_credit_score=("credit_score", "mean")
).round(2)

print("\nBusiness Segment Analysis:")
print(summary.to_string())

summary.to_csv("reports/eda/business_segments.csv")

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df,
    x="business_type",
    y="dscr_proxy",
    showfliers=False
)

plt.title("Debt Service Coverage by Business Type")
plt.tight_layout()
plt.savefig("reports/eda/segment_risk.png", dpi=300)
plt.show()

df["risk_category"] = pd.cut(
    df["dscr_proxy"],
    bins=[-np.inf, 1, 1.25, 1.5, np.inf],
    labels=["High", "Elevated", "Moderate", "Low"],
    right=False
)

df["risk_category"] = (
    df["risk_category"]
    .cat.add_categories(["Unknown"])
    .fillna("Unknown")
)

risk_counts = df["risk_category"].value_counts()

print("\nRisk Distribution:")
print(risk_counts)

plt.figure(figsize=(9, 5))

risk_counts.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Customer Financial Risk Distribution")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/eda/risk_distribution.png", dpi=300)
plt.show()

retail = df.loc[
    df["business_type"] == "Retail",
    "profit_margin"
].dropna()

manufacturing = df.loc[
    df["business_type"] == "Manufacturing",
    "profit_margin"
].dropna()

t_stat, p_value = stats.ttest_ind(
    retail,
    manufacturing,
    equal_var=False
)

print("\nHypothesis Testing")
print("Retail mean:", retail.mean())
print("Manufacturing mean:", manufacturing.mean())
print("T-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject null hypothesis")
else:
    print("Fail to reject null hypothesis")

df.to_csv(
    "data/processed/customers_analysed.csv",
    index=False
)

print("\nEDA completed successfully.")