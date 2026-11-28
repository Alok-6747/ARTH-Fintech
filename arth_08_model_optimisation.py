import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.base import clone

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

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

svm = clone(joblib.load("models/svm.pkl"))

xgb = clone(joblib.load("models/xgboost.pkl"))

lr = clone(joblib.load(
    "models/logistic_regression.pkl"
))

svm_params = {
    "classifier__C": [0.1, 1, 5, 10],
    "classifier__gamma": ["scale", 0.01, 0.1],
    "classifier__kernel": ["rbf"]
}

svm_search = GridSearchCV(
    svm,
    param_grid=svm_params,
    scoring="roc_auc",
    cv=cv,
    n_jobs=2,
    verbose=2
)

svm_search.fit(X_train, y_train)

print("\nBest SVM Parameters:")
print(svm_search.best_params_)

print("Best SVM AUC:", svm_search.best_score_)

xgb.set_params(classifier__n_jobs=2)

xgb_params = {
    "classifier__n_estimators": [100, 200, 300, 500],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 1.0],
    "classifier__reg_alpha": [0, 0.1, 0.5, 1],
    "classifier__reg_lambda": [1, 2, 5, 10]
}

xgb_search = RandomizedSearchCV(
    xgb,
    param_distributions=xgb_params,
    n_iter=20,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=2,
    verbose=2
)

xgb_search.fit(X_train, y_train)

print("\nBest XGBoost Parameters:")
print(xgb_search.best_params_)

print("Best XGBoost AUC:", xgb_search.best_score_)

lr_params = {
    "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    lr,
    param_grid=lr_params,
    scoring="roc_auc",
    cv=cv,
    n_jobs=2
)

lr_search.fit(X_train, y_train)

print("\nBest Logistic Regression Parameters:")
print(lr_search.best_params_)

print("Best Logistic AUC:", lr_search.best_score_)

searches = {
    "SVM": svm_search,
    "XGBoost": xgb_search,
    "Logistic Regression": lr_search
}

results = []

for name, search in searches.items():

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        search.best_estimator_,
        f"models/tuned_{filename}.pkl"
    )

    results.append({
        "Model": name,
        "Tuned ROC AUC": search.best_score_,
        "Best Parameters": str(search.best_params_)
    })

    pd.DataFrame(search.cv_results_).to_csv(
        f"reports/ml/tuning_{filename}.csv",
        index=False
    )

results = pd.DataFrame(results)

results = results.sort_values(
    "Tuned ROC AUC",
    ascending=False
)

results.to_csv(
    "reports/ml/tuned_model_comparison.csv",
    index=False
)

print("\nOPTIMISED MODEL LEADERBOARD")
print(results.to_string(index=False))

baseline = pd.read_csv(
    "reports/ml/cv_model_comparison.csv"
)

comparison = results.merge(
    baseline[["Model", "roc_auc"]],
    on="Model"
)

comparison = comparison.rename(
    columns={"roc_auc": "Baseline ROC AUC"}
)

comparison["Improvement"] = (
    comparison["Tuned ROC AUC"]
    - comparison["Baseline ROC AUC"]
)

print(comparison.round(4).to_string(index=False))

comparison.set_index("Model")[
    ["Baseline ROC AUC", "Tuned ROC AUC"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Before vs After Hyperparameter Tuning")
plt.ylabel("ROC AUC")
plt.xticks(rotation=0)
plt.ylim(0, 1.05)
plt.tight_layout()

plt.savefig(
    "reports/ml/tuning_comparison.png",
    dpi=300
)

plt.show()

