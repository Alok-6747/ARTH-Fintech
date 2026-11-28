#TRAIN TEST DATA#
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    roc_auc_score, confusion_matrix,
    classification_report, roc_curve,
    average_precision_score
)

df = pd.read_csv(
    "data/processed/customers_ml_ready.csv"
)

X = df.drop(columns=["customer_id", "default"])
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining default rate:", y_train.mean())
print("Testing default rate:", y_test.mean())

#BUILD PRE_PROCESSING PIPELINE#
numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline,
     categorical_features)
])

#TRAIN LOGISTIC REGG#
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("\nModel trained successfully.")

#EVALUATE MODEL PERFORMANCE#
results = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC AUC": roc_auc_score(y_test, y_prob),
    "Average Precision": average_precision_score(
        y_test, y_prob
    )
}

print("\nMODEL PERFORMANCE")

for key, value in results.items():
    print(f"{key}: {value}")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, zero_division=0
))

print("\nMajority-class baseline accuracy:")
print(1 - y_test.mean())

#CONFUSION MATRIX AND ROC CURVE#
Path("reports/ml").mkdir(
    parents=True, exist_ok=True
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-default", "Default"],
    yticklabels=["Non-default", "Default"],
    ax=axes[0]
)

axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

fpr, tpr, thresholds = roc_curve(
    y_test, y_prob
)

axes[1].plot(
    fpr, tpr,
    label=f"AUC = {results['ROC AUC']:.3f}"
)

axes[1].plot([0, 1], [0, 1], "--")
axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    "reports/ml/logistic_evaluation.png",
    dpi=300
)

#SAVING TRAINED MODELS AND PREDICTIONS#
Path("reports/ml").mkdir(
    parents=True, exist_ok=True
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-default", "Default"],
    yticklabels=["Non-default", "Default"],
    ax=axes[0]
)

axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

fpr, tpr, thresholds = roc_curve(
    y_test, y_prob
)

axes[1].plot(
    fpr, tpr,
    label=f"AUC = {results['ROC AUC']:.3f}"
)

axes[1].plot([0, 1], [0, 1], "--")
axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    "reports/ml/logistic_evaluation.png",
    dpi=300
)