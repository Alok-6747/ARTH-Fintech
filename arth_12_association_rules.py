import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

df = pd.read_csv(
    "data/processed/customers_ml_ready.csv"
)

Path("reports/association").mkdir(
    parents=True, exist_ok=True
)

transactions = pd.DataFrame({
    "Low_Credit_Score": df["credit_score"] < 650,
    "High_Credit_Score": df["credit_score"] >= 750,

    "Low_DSCR": df["dscr_proxy"] < 1,
    "Strong_DSCR": df["dscr_proxy"] >= 1.5,

    "High_Debt": df["debt_burden"] > 0.6,
    "Low_Debt": df["debt_burden"] < 0.3,

    "Low_Liquidity": df["reserve_coverage"] < 0.5,
    "Strong_Liquidity": df["reserve_coverage"] >= 2,

    "Low_Margin": df["profit_margin"] < 0.15,
    "High_Margin": df["profit_margin"] >= 0.30,

    "Young_Business": df["business_age"] <= 3,
    "Frequent_Late_Payments": df["past_late_payments"] >= 3,

    "Default": df["default"] == 1
})

required = [
    "credit_score", "dscr_proxy",
    "debt_burden", "reserve_coverage",
    "profit_margin"
]

# Exclude incomplete financial records
transactions = transactions.loc[
    df[required].notna().all(axis=1)
].astype(bool)

print("Transaction shape:", transactions.shape)
print(transactions.head())

frequent_items = apriori(
    transactions,
    min_support=0.01,
    use_colnames=True,
    max_len=4
)

print("\nFrequent Itemsets:")
print(
    frequent_items.sort_values(
        "support", ascending=False
    ).head(15)
)

rules = association_rules(
    frequent_items,
    metric="lift",
    min_threshold=1.2
)

print("\nTotal rules discovered:", len(rules))

default_rules = rules[
    rules["consequents"].apply(
        lambda x: x == frozenset(["Default"])
    )
].copy()

default_rules = default_rules[
    default_rules["confidence"] >= 0.30
]

default_rules = default_rules.sort_values(
    "lift", ascending=False
)

default_rules["risk_pattern"] = (
    default_rules["antecedents"].apply(
        lambda x: " + ".join(sorted(x))
    )
)

columns = [
    "risk_pattern",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction"
]

print("\nTOP FINANCIAL RISK PATTERNS")

print(
    default_rules[columns]
    .head(15)
    .round(4)
    .to_string(index=False)
)


top = default_rules.head(10).copy()

if not top.empty:

    fig, axes = plt.subplots(
        1, 2, figsize=(18, 8)
    )

    axes[0].barh(
        top["risk_pattern"],
        top["confidence"] * 100
    )

    axes[0].set_title("Default Rate by Risk Pattern")
    axes[0].set_xlabel("Default Probability (%)")
    axes[0].invert_yaxis()

    axes[1].scatter(
        default_rules["support"],
        default_rules["confidence"],
        c=default_rules["lift"],
        cmap="viridis",
        s=80,
        alpha=0.7
    )

    axes[1].set_xlabel("Support")
    axes[1].set_ylabel("Confidence")
    axes[1].set_title("Association Rule Strength")

    plt.tight_layout()

    plt.savefig(
        "reports/association/risk_patterns.png",
        dpi=300
    )

    frequent_items.to_csv(
    "reports/association/frequent_itemsets.csv",
    index=False
)

default_rules[columns].to_csv(
    "reports/association/default_risk_rules.csv",
    index=False
)

print("\nAssociation Rule Mining completed.")
print("Default-related rules:", len(default_rules))

plt.show()

