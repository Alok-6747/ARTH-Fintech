
# ============================================================
# ARTH - STEP 14: CNN, RNN AND LSTM FORECASTING
# ============================================================


# ============================================================
# 14.1 - IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Computing device:", device)

Path("models").mkdir(exist_ok=True)

Path("reports/deep_forecasting").mkdir(
    parents=True, exist_ok=True
)


# ============================================================
# 14.2 - LOAD HISTORICAL FINANCIAL DATA
# ============================================================

df = pd.read_csv(
    "data/raw/financial_history.csv"
)

df = df.sort_values(
    ["customer_id", "month"]
).reset_index(drop=True)

features = [
    "revenue",
    "expenses",
    "operating_profit",
    "existing_emi"
]

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

features += ["month_sin", "month_cos"]

print("Historical dataset:", df.shape)


# ============================================================
# 14.3 - FEATURE SCALING
# ============================================================

feature_scaler = StandardScaler()
target_scaler = StandardScaler()

# Fit scalers only on training-period data

training_rows = df["month"] <= 15

feature_scaler.fit(
    df.loc[training_rows, features]
)

target_scaler.fit(
    df.loc[training_rows, ["revenue"]]
)

scaled_features = feature_scaler.transform(
    df[features]
)

scaled_target = target_scaler.transform(
    df[["revenue"]]
).ravel()


# ============================================================
# 14.4 - CREATE SEQUENTIAL DATA
# ============================================================

sequence_length = 6

X_sequences = []
y_sequences = []
target_months = []
customer_ids = []
naive_predictions = []

for customer_id, group in df.groupby("customer_id"):

    indices = group.index.to_numpy()

    for i in range(sequence_length, len(indices)):

        previous = indices[i-sequence_length:i]
        current = indices[i]

        X_sequences.append(
            scaled_features[previous]
        )

        y_sequences.append(
            scaled_target[current]
        )

        target_months.append(
            df.loc[current, "month"]
        )

        customer_ids.append(customer_id)

        naive_predictions.append(
            df.loc[previous[-1], "revenue"]
        )

X = np.asarray(
    X_sequences, dtype=np.float32
)

y = np.asarray(
    y_sequences, dtype=np.float32
).reshape(-1, 1)

months = np.asarray(target_months)
customer_ids = np.asarray(customer_ids)
naive_predictions = np.asarray(naive_predictions)

print("Sequence shape:", X.shape)


# ============================================================
# 14.5 - CHRONOLOGICAL DATA SPLITTING
# ============================================================

train_mask = months <= 15

val_mask = (
    (months > 15) & (months <= 18)
)

test_mask = months > 18

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nDATASET SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 14.6 - PYTORCH TENSORS AND DATALOADERS
# ============================================================

def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y)
    )

    return DataLoader(
        dataset,
        batch_size=512,
        shuffle=shuffle
    )

train_loader = make_loader(
    X_train, y_train, shuffle=True
)

val_loader = make_loader(X_val, y_val)

test_loader = make_loader(X_test, y_test)

input_size = X_train.shape[2]


# ============================================================
# 14.7 - CONVOLUTIONAL NEURAL NETWORK
# ============================================================

class CNNModel(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv1d(
                input_size, 32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                32, 64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU()
        )

        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * sequence_length, 32
            ),

            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        x = x.transpose(1, 2)

        x = self.conv(x)

        return self.fc(x)


# ============================================================
# 14.8 - RECURRENT NEURAL NETWORK
# ============================================================

class RNNModel(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        output, hidden = self.rnn(x)

        return self.fc(
            output[:, -1, :]
        )


# ============================================================
# 14.9 - LONG SHORT-TERM MEMORY NETWORK
# ============================================================

class LSTMModel(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        return self.fc(
            output[:, -1, :]
        )


# ============================================================
# 14.10 - COMMON TRAINING FUNCTION
# ============================================================

def train_model(model, name, epochs=30):

    model = model.to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    history = {
        "train": [],
        "validation": []
    }

    best_loss = float("inf")
    best_state = None

    patience = 5
    waiting = 0

    print(f"\nTRAINING {name}")

    for epoch in range(epochs):

        model.train()

        train_loss = 0

        for xb, yb in train_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            predictions = model(xb)

            loss = criterion(
                predictions, yb
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            train_loss += (
                loss.item() * len(xb)
            )

        train_loss /= len(
            train_loader.dataset
        )

        # Validation

        model.eval()

        val_loss = 0

        with torch.no_grad():

            for xb, yb in val_loader:

                xb = xb.to(device)
                yb = yb.to(device)

                predictions = model(xb)

                loss = criterion(
                    predictions, yb
                )

                val_loss += (
                    loss.item() * len(xb)
                )

        val_loss /= len(
            val_loader.dataset
        )

        history["train"].append(train_loss)
        history["validation"].append(val_loss)

        print(
            f"Epoch {epoch+1:02d}/{epochs}"
            f" | Train: {train_loss:.5f}"
            f" | Val: {val_loss:.5f}"
        )

        # Early stopping

        if val_loss < best_loss:

            best_loss = val_loss

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            waiting = 0

        else:

            waiting += 1

            if waiting >= patience:

                print("Early stopping activated.")

                break

    if best_state is None:
        raise RuntimeError("No valid model weights.")

    model.load_state_dict(best_state)

    torch.save(
        best_state,
        f"models/{name.lower()}_forecaster.pt"
    )

    return model, history


# ============================================================
# 14.11 - TRAIN ALL THREE MODELS
# ============================================================

models = {
    "CNN": CNNModel(input_size),
    "RNN": RNNModel(input_size),
    "LSTM": LSTMModel(input_size)
}

trained_models = {}
histories = {}

for name, model in models.items():

    trained_model, history = train_model(
        model, name
    )

    trained_models[name] = trained_model
    histories[name] = history


# ============================================================
# 14.12 - MODEL EVALUATION
# ============================================================

actual = target_scaler.inverse_transform(
    y_test
).ravel()

results = []

prediction_df = pd.DataFrame({

    "customer_id": customer_ids[test_mask],

    "month": months[test_mask],

    "actual_revenue": actual
})

for name, model in trained_models.items():

    model.eval()

    predictions = []

    with torch.no_grad():

        for xb, yb in test_loader:

            output = model(
                xb.to(device)
            )

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions
    )

    predictions = target_scaler.inverse_transform(
        predictions
    ).ravel()

    predictions = np.maximum(
        predictions, 0
    )

    prediction_df[name] = predictions

    results.append({

        "Model": name,

        "MAE": mean_absolute_error(
            actual, predictions
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual, predictions
            )
        ),

        "R2": r2_score(
            actual, predictions
        )
    })


# ============================================================
# 14.13 - NAIVE FORECASTING BASELINE
# ============================================================

baseline = naive_predictions[test_mask]

prediction_df["Naive"] = baseline

results.append({

    "Model": "Naive",

    "MAE": mean_absolute_error(
        actual, baseline
    ),

    "RMSE": np.sqrt(
        mean_squared_error(actual, baseline)
    ),

    "R2": r2_score(
        actual, baseline
    )
})

leaderboard = pd.DataFrame(results)

leaderboard = leaderboard.sort_values(
    "RMSE"
)

print("\nDEEP FORECASTING LEADERBOARD")

print(
    leaderboard.round(4).to_string(
        index=False
    )
)


# ============================================================
# 14.14 - SAVE MODELS AND RESULTS
# ============================================================

leaderboard.to_csv(
    "reports/deep_forecasting/leaderboard.csv",
    index=False
)

prediction_df.to_csv(
    "reports/deep_forecasting/predictions.csv",
    index=False
)

joblib.dump({

    "feature_scaler": feature_scaler,

    "target_scaler": target_scaler,

    "features": features,

    "sequence_length": sequence_length

}, "models/deep_forecasting_scalers.pkl")

for name, history in histories.items():

    pd.DataFrame(history).to_csv(
        f"reports/deep_forecasting/{name}_history.csv",
        index=False
    )


# ============================================================
# 14.15 - VISUALISE MODEL PERFORMANCE
# ============================================================

fig, axes = plt.subplots(
    2, 2, figsize=(16, 11)
)

# Graph 1 - Training loss

for name, history in histories.items():

    axes[0, 0].plot(
        history["train"],
        label=name
    )

axes[0, 0].set_title("Training Loss")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("MSE")
axes[0, 0].legend()


# Graph 2 - Validation loss

for name, history in histories.items():

    axes[0, 1].plot(
        history["validation"],
        label=name
    )

axes[0, 1].set_title("Validation Loss")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].legend()


# Graph 3 - RMSE comparison

axes[1, 0].bar(
    leaderboard["Model"],
    leaderboard["RMSE"]
)

axes[1, 0].set_title("Forecasting Error Comparison")
axes[1, 0].set_ylabel("RMSE (INR)")


# Graph 4 - Monthly revenue forecasts

monthly = prediction_df.groupby("month")[
    ["actual_revenue", "CNN", "RNN", "LSTM"]
].mean()

monthly.plot(
    ax=axes[1, 1],
    marker="o"
)

axes[1, 1].set_title(
    "Actual vs Forecasted Monthly Revenue"
)

axes[1, 1].set_ylabel("Revenue (INR)")

plt.tight_layout()

plt.savefig(
    "reports/deep_forecasting/model_comparison.png",
    dpi=300
)

print("\nSTEP 14 COMPLETED SUCCESSFULLY")

plt.show()
