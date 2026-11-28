
# ============================================================
# ARTH - STEP 13: NEURAL NETWORK FROM SCRATCH USING NUMPY
# ============================================================


# ============================================================
# 13.1 - IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

Path("models").mkdir(parents=True, exist_ok=True)

Path("reports/deep_learning").mkdir(
    parents=True, exist_ok=True
)


# ============================================================
# 13.2 - DATA LOADING AND PREPROCESSING
# ============================================================

df = pd.read_csv(
    "data/processed/customers_ml_ready.csv"
)

X = df.drop(columns=["customer_id", "default"])
y = df["default"]

# Remove potential target leakage
X = X.drop(
    columns=["default_probability", "probability_of_default",
             "default_prob", "pd"],
    errors="ignore"
)

# Training and testing split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Separate validation dataset

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Reuse existing preprocessing architecture

preprocessor = clone(
    joblib.load("models/xgboost.pkl")
    .named_steps["preprocessor"]
)

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Convert sparse matrices into NumPy arrays

def to_dense(X):

    if issparse(X):
        X = X.toarray()

    return np.asarray(X, dtype=np.float64)


X_train = to_dense(X_train)
X_val = to_dense(X_val)
X_test = to_dense(X_test)

y_train = y_train.to_numpy().reshape(-1, 1)
y_val = y_val.to_numpy().reshape(-1, 1)
y_test = y_test.to_numpy().reshape(-1, 1)

print("\nDATASET INFORMATION")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)


# ============================================================
# 13.3 - ACTIVATION FUNCTIONS AND LOSS FUNCTION
# ============================================================

# Sigmoid activation function

def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


# ReLU activation function

def relu(z):

    return np.maximum(0, z)


# Derivative of ReLU

def relu_derivative(z):

    return (z > 0).astype(float)


# Binary Cross-Entropy Loss

def binary_cross_entropy(y, p):

    p = np.clip(p, 1e-8, 1 - 1e-8)

    return -np.mean(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
    )


# ============================================================
# 13.4 - NEURAL NETWORK CLASS AND WEIGHT INITIALISATION
# ============================================================

class NeuralNetwork:

    def __init__(self, input_size):

        rng = np.random.default_rng(42)

        # Input layer to hidden layer 1

        self.W1 = rng.normal(
            0,
            np.sqrt(2 / input_size),
            (input_size, 32)
        )

        self.b1 = np.zeros((1, 32))

        # Hidden layer 1 to hidden layer 2

        self.W2 = rng.normal(
            0,
            np.sqrt(2 / 32),
            (32, 16)
        )

        self.b2 = np.zeros((1, 16))

        # Hidden layer 2 to output layer

        self.W3 = rng.normal(
            0,
            np.sqrt(1 / 16),
            (16, 1)
        )

        self.b3 = np.zeros((1, 1))


    # --------------------------------------------------------
    # FORWARD PROPAGATION
    # --------------------------------------------------------

    def forward(self, X):

        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = sigmoid(self.Z3)

        return self.A3


    # --------------------------------------------------------
    # BACKPROPAGATION AND GRADIENT DESCENT
    # --------------------------------------------------------

    def backward(self, X, y, lr):

        m = len(X)

        # Output layer gradients

        dZ3 = self.A3 - y

        dW3 = self.A2.T @ dZ3 / m

        db3 = np.sum(
            dZ3, axis=0, keepdims=True
        ) / m

        # Hidden layer 2 gradients

        dZ2 = (
            dZ3 @ self.W3.T
            * relu_derivative(self.Z2)
        )

        dW2 = self.A1.T @ dZ2 / m

        db2 = np.sum(
            dZ2, axis=0, keepdims=True
        ) / m

        # Hidden layer 1 gradients

        dZ1 = (
            dZ2 @ self.W2.T
            * relu_derivative(self.Z1)
        )

        dW1 = X.T @ dZ1 / m

        db1 = np.sum(
            dZ1, axis=0, keepdims=True
        ) / m

        # Update weights and biases

        self.W1 -= lr * dW1
        self.b1 -= lr * db1

        self.W2 -= lr * dW2
        self.b2 -= lr * db2

        self.W3 -= lr * dW3
        self.b3 -= lr * db3


# ============================================================
# 13.5 - NETWORK INITIALISATION AND MODEL TRAINING
# ============================================================

network = NeuralNetwork(X_train.shape[1])

epochs = 200
learning_rate = 0.01
batch_size = 128

loss_history = []
val_loss_history = []

rng = np.random.default_rng(42)

best_val_loss = float("inf")
best_weights = None
best_epoch = 0

print("\nNEURAL NETWORK ARCHITECTURE")
print("Input neurons:", X_train.shape[1])
print("Hidden layer 1: 32 neurons")
print("Hidden layer 2: 16 neurons")
print("Output layer: 1 neuron")

print("\nTRAINING STARTED\n")

for epoch in range(epochs):

    indices = rng.permutation(len(X_train))

    # Mini-batch gradient descent

    for start in range(0, len(X_train), batch_size):

        idx = indices[start:start + batch_size]

        X_batch = X_train[idx]
        y_batch = y_train[idx]

        network.forward(X_batch)

        network.backward(
            X_batch,
            y_batch,
            learning_rate
        )

    # Calculate training loss

    train_predictions = network.forward(X_train)

    train_loss = binary_cross_entropy(
        y_train,
        train_predictions
    )

    # Calculate validation loss

    val_predictions = network.forward(X_val)

    val_loss = binary_cross_entropy(
        y_val,
        val_predictions
    )

    loss_history.append(train_loss)
    val_loss_history.append(val_loss)

    # Save best performing weights

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        best_weights = {
            "W1": network.W1.copy(),
            "b1": network.b1.copy(),
            "W2": network.W2.copy(),
            "b2": network.b2.copy(),
            "W3": network.W3.copy(),
            "b3": network.b3.copy()
        }

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs}"
            f" | Train Loss: {train_loss:.5f}"
            f" | Validation Loss: {val_loss:.5f}"
        )


# Restore best validation weights

if best_weights is not None:

    for name, value in best_weights.items():

        setattr(network, name, value)

else:

    raise RuntimeError(
        "Training failed to produce valid model weights."
    )

print("\nBest Epoch:", best_epoch)
print("Best Validation Loss:", best_val_loss)


# ============================================================
# 13.6 - MODEL EVALUATION
# ============================================================

y_prob = network.forward(X_test).ravel()

y_pred = (y_prob >= 0.5).astype(int)

actual = y_test.ravel()

results = {

    "Accuracy": accuracy_score(
        actual, y_pred
    ),

    "Precision": precision_score(
        actual, y_pred, zero_division=0
    ),

    "Recall": recall_score(
        actual, y_pred, zero_division=0
    ),

    "F1 Score": f1_score(
        actual, y_pred, zero_division=0
    ),

    "ROC AUC": roc_auc_score(
        actual, y_prob
    )
}

print("\n" + "=" * 50)
print("NEURAL NETWORK PERFORMANCE")
print("=" * 50)

for key, value in results.items():

    print(f"{key}: {value:.4f}")

print("\nCONFUSION MATRIX")

cm = confusion_matrix(actual, y_pred)

print(cm)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        actual,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 13.7 - SAVE MODEL, METRICS AND PREDICTIONS
# ============================================================

np.savez(
    "models/numpy_neural_network.npz",

    W1=network.W1,
    b1=network.b1,

    W2=network.W2,
    b2=network.b2,

    W3=network.W3,
    b3=network.b3
)

joblib.dump(
    preprocessor,
    "models/nn_preprocessor.pkl"
)

pd.DataFrame([results]).to_csv(
    "reports/deep_learning/numpy_nn_metrics.csv",
    index=False
)

history = pd.DataFrame({

    "epoch": range(1, epochs + 1),

    "training_loss": loss_history,

    "validation_loss": val_loss_history
})

history.to_csv(
    "reports/deep_learning/training_history.csv",
    index=False
)

predictions_df = pd.DataFrame({

    "customer_id": df.loc[y_test_index, "customer_id"]
        .to_numpy()
        if False else np.arange(len(actual)),

    "actual_default": actual,

    "predicted_default": y_pred,

    "predicted_probability": y_prob
})

# Use original test indices to identify customers

predictions_df = predictions_df.drop(
    columns=["customer_id"]
)

predictions_df.to_csv(
    "reports/deep_learning/nn_predictions.csv",
    index=False
)


# ============================================================
# 13.8 - VISUALISATION
# ============================================================

fig, axes = plt.subplots(
    1, 3, figsize=(19, 6)
)

# Graph 1 - Training and validation loss

axes[0].plot(
    range(1, epochs + 1),
    loss_history,
    label="Training Loss"
)

axes[0].plot(
    range(1, epochs + 1),
    val_loss_history,
    label="Validation Loss"
)

axes[0].axvline(
    best_epoch,
    color="red",
    linestyle="--",
    label="Best Epoch"
)

axes[0].set_title("Neural Network Learning Curve")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Binary Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)


# Graph 2 - Confusion matrix

axes[1].imshow(cm, cmap="Blues")

for i in range(2):

    for j in range(2):

        axes[1].text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            fontsize=16,
            color="white" if cm[i, j] > cm.max()/2
            else "black"
        )

axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])

axes[1].set_xticklabels(
    ["Non-default", "Default"]
)

axes[1].set_yticklabels(
    ["Non-default", "Default"]
)

axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")


# Graph 3 - Performance metrics

axes[2].bar(
    list(results.keys()),
    list(results.values())
)

axes[2].set_ylim(0, 1.1)
axes[2].set_title("Neural Network Performance")
axes[2].tick_params(axis="x", rotation=30)

for i, value in enumerate(results.values()):

    axes[2].text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "reports/deep_learning/neural_network_results.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n" + "=" * 50)
print("STEP 13 COMPLETED SUCCESSFULLY")
print("Neural network and reports saved.")
print("=" * 50)

plt.show()



