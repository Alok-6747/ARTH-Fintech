
# ============================================================
# ARTH - STEP 16.1: MODEL AND FEATURE AUDIT
# ============================================================

import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ============================================================
# 1. DATASET AUDIT
# ============================================================

print("\n========== DATASET AUDIT ==========")

for path in sorted((ROOT / "data").rglob("*.csv")):

    df = pd.read_csv(path, nrows=5)

    print("\nDATASET:", path.name)
    print("COLUMNS:", df.columns.tolist())


# ============================================================
# 2. MODEL AUDIT
# ============================================================

model_files = [
    "calibrated_credit_model.pkl",
    "tuned_xgboost.pkl",
    "tuned_svm.pkl",
    "customer_segmentation.pkl",
    "revenue_forecaster.pkl",
    "deep_forecasting_scalers.pkl"
]

def inspect_model(obj, depth=0):

    if depth > 5:
        return

    prefix = "  " * depth

    print(prefix + "Type:", type(obj).__name__)

    if isinstance(obj, dict):

        print(prefix + "Keys:", list(obj.keys()))

        for key, value in obj.items():

            print(prefix + str(key) + ":")

            if isinstance(value, (str, int, float, list, tuple)):
                print(value)

            else:
                inspect_model(value, depth + 1)

        return

    for attr in [
        "feature_names_in_",
        "n_features_in_",
        "classes_"
    ]:

        if hasattr(obj, attr):
            print(prefix + attr + ":",
                  getattr(obj, attr))

    if hasattr(obj, "named_steps"):

        for name, step in obj.named_steps.items():

            print(prefix + "Pipeline step:", name)
            inspect_model(step, depth + 1)

    if hasattr(obj, "transformers_"):

        for name, transformer, columns in obj.transformers_:

            print(prefix + "Transformer:", name)
            print(prefix + "Columns:", columns)

    if hasattr(obj, "estimator"):

        estimator = obj.estimator

        if estimator is not None:
            inspect_model(estimator, depth + 1)


for filename in model_files:

    print("\n" + "=" * 60)
    print("MODEL:", filename)

    try:

        model = joblib.load(
            ROOT / "models" / filename
        )

        inspect_model(model)

    except Exception as error:

        print("ERROR:", error)


# ============================================================
# 3. POTENTIAL TARGET LEAKAGE
# ============================================================

df = pd.read_csv(
    ROOT / "data/processed/customers_ml_ready.csv"
)

print("\n========== TARGET LEAKAGE CHECK ==========")

suspect_columns = [
    col for col in df.columns
    if any(word in col.lower() for word in [
        "default",
        "target",
        "outcome",
        "probability",
        "risk_score"
    ])
]

print("Columns requiring review:", suspect_columns)

print("\nDataset shape:", df.shape)

if "default" in df.columns:

    print("\nDefault distribution:")
    print(df["default"].value_counts())

    print("\nDefault rate:",
          df["default"].mean())


# ============================================================
# 4. FINANCIAL ENGINE AUDIT
# ============================================================

print("\n========== FINANCIAL ENGINE ==========")

financial_files = [
    "reports/finance/lending_summary.csv",
    "reports/finance/threshold_analysis.csv",
    "reports/clustering/customer_profiles.csv",
    "reports/transformer/final_leaderboard.csv"
]

for filename in financial_files:

    path = ROOT / filename

    if path.exists():

        report = pd.read_csv(path)

        print("\nREPORT:", path.name)
        print(report.head().to_string(index=False))


# ============================================================
# 5. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("ARTH MODEL AUDIT COMPLETED")
print("=" * 60)
