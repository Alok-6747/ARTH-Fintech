#IMPORT AND DATASET PRESENTATION#
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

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

Path("models").mkdir(exist_ok=True)
Path("reports/ml").mkdir(parents=True, exist_ok=True)

#PREPROCESSING PIPELINE#
num_cols = X_train.select_dtypes(
    include=np.number
).columns.tolist()

cat_cols = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ]), cat_cols)
])
#DEFINE ALL 7 ML MODELS#
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=15
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1,
        probability=True,
        random_state=42
    ),

    "Naive Bayes": GaussianNB(),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}
#CROSS VALIDATION AND  Model Training#
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

results = []

for name, estimator in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", estimator)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    result = {"Model": name}

    for metric in scoring:
        result[metric] = scores[
            f"test_{metric}"
        ].mean()

    result["auc_std"] = scores[
        "test_roc_auc"
    ].std()

    results.append(result)

    pipeline.fit(X_train, y_train)

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"models/{filename}.pkl"
    )

    print("ROC-AUC:", round(result["roc_auc"], 4))
    print("F1 Score:", round(result["f1"], 4))
#GENERATE MODEL LEADERBOARD#
leaderboard = pd.DataFrame(results)

leaderboard = leaderboard.sort_values(
    "roc_auc",
    ascending=False
).reset_index(drop=True)

print("\nMODEL LEADERBOARD\n")
print(leaderboard.round(4).to_string(index=False))

leaderboard.to_csv(
    "reports/ml/cv_model_comparison.csv",
    index=False
)

print("\nBest model:", leaderboard.iloc[0]["Model"])


#Visualize model comparison#
leaderboard = pd.DataFrame(results)

leaderboard = leaderboard.sort_values(
    "roc_auc",
    ascending=False
).reset_index(drop=True)

print("\nMODEL LEADERBOARD\n")
print(leaderboard.round(4).to_string(index=False))

leaderboard.to_csv(
    "reports/ml/cv_model_comparison.csv",
    index=False
)

print("\nBest model:", leaderboard.iloc[0]["Model"])