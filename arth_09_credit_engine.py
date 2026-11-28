import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score

df = pd.read_csv(
    "data/processed/customers_ml_ready.csv"
)

X = df.drop(columns=["customer_id", "default"])
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = clone(
    joblib.load("models/tuned_xgboost.pkl")
)

calibrated = CalibratedClassifierCV(
    model,
    method="sigmoid",
    cv=5
)

calibrated.fit(X_train, y_train)

probabilities = calibrated.predict_proba(X_test)[:, 1]

print("ROC AUC:", roc_auc_score(y_test, probabilities))
print("Brier Score:", brier_score_loss(y_test, probabilities))

joblib.dump(
    calibrated,
    "models/calibrated_credit_model.pkl"
)

portfolio = df.loc[X_test.index].copy()

portfolio["pd"] = probabilities
portfolio["lgd"] = 0.60
portfolio["ead"] = portfolio["requested_loan"]

portfolio["expected_credit_loss"] = (
    portfolio["pd"]
    * portfolio["lgd"]
    * portfolio["ead"]
)

portfolio["interest_income"] = (
    portfolio["ead"]
    * portfolio["annual_interest_rate"]
    * (1 - portfolio["pd"])
)

portfolio["funding_cost"] = (
    portfolio["ead"] * 0.10
)

portfolio["operating_cost"] = (
    portfolio["ead"] * 0.02
)

portfolio["expected_profit"] = (
    portfolio["interest_income"]
    - portfolio["funding_cost"]
    - portfolio["operating_cost"]
    - portfolio["expected_credit_loss"]
)

portfolio["expected_roi"] = (
    portfolio["expected_profit"]
    / portfolio["ead"]
)

print(portfolio[
    ["customer_id", "pd", "ead",
     "expected_credit_loss", "expected_profit"]
].head(10))

portfolio["decision"] = np.select(
    [
        portfolio["expected_profit"] <= 0,
        portfolio["dscr_proxy"].isna(),
        portfolio["dscr_proxy"] < 1.25
    ],
    [
        "Reject",
        "Manual Review",
        "Manual Review"
    ],
    default="Approve"
)

summary = portfolio.groupby("decision").agg(
    customers=("customer_id", "count"),
    total_exposure=("ead", "sum"),
    expected_loss=("expected_credit_loss", "sum"),
    expected_profit=("expected_profit", "sum"),
    actual_default_rate=("default", "mean")
)

print("\nLENDING PORTFOLIO SUMMARY")
print(summary.round(2).to_string())

results = []

for threshold in np.arange(0.01, 0.51, 0.01):

    approved = portfolio[
        (portfolio["pd"] <= threshold)
        & (portfolio["dscr_proxy"] >= 1.25)
    ]

    results.append({
        "threshold": threshold,
        "approved_customers": len(approved),
        "approval_rate": len(approved) / len(portfolio),
        "total_exposure": approved["ead"].sum(),
        "expected_loss": approved[
            "expected_credit_loss"
        ].sum(),
        "expected_profit": approved[
            "expected_profit"
        ].sum()
    })

results = pd.DataFrame(results)

best = results.loc[
    results["expected_profit"].idxmax()
]

print("\nBEST SIMULATED LENDING THRESHOLD")
print(best)

Path("reports/finance").mkdir(
    parents=True, exist_ok=True
)

portfolio.to_csv(
    "reports/finance/credit_portfolio.csv",
    index=False
)

summary.to_csv(
    "reports/finance/lending_summary.csv"
)

results.to_csv(
    "reports/finance/threshold_analysis.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.plot(
    results["threshold"],
    results["expected_profit"],
    linewidth=2
)

plt.axvline(
    best["threshold"],
    color="red",
    linestyle="--",
    label="Optimal simulated threshold"
)

plt.xlabel("Default Probability Threshold")
plt.ylabel("Expected Portfolio Profit (INR)")
plt.title("Lending Threshold vs Expected Profit")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/finance/profit_optimisation.png",
    dpi=300
)

print("\nCredit engine completed successfully.")

plt.show()

