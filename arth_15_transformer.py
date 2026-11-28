
# ============================================================
# ARTH - STEP 15: TRANSFORMER FINANCIAL FORECASTING
# ============================================================


# ============================================================
# 15.1 - IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

keras.utils.set_random_seed(42)

Path("models").mkdir(exist_ok=True)

Path("reports/transformer").mkdir(
    parents=True, exist_ok=True
)

print("TensorFlow version:", tf.__version__)


# ============================================================
# 15.2 - LOAD DATA AND EXISTING SCALERS
# ============================================================

df = pd.read_csv(
    "data/raw/financial_history.csv"
)

df = df.sort_values(
    ["customer_id", "month"]
).reset_index(drop=True)

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

artifacts = joblib.load(
    "models/deep_forecasting_scalers.pkl"
)

feature_scaler = artifacts["feature_scaler"]
target_scaler = artifacts["target_scaler"]

features = artifacts["features"]

sequence_length = artifacts["sequence_length"]

scaled_features = feature_scaler.transform(
    df[features]
)

scaled_target = target_scaler.transform(
    df[["revenue"]]
).ravel()

print("Financial history:", df.shape)


# ============================================================
# 15.3 - CREATE FINANCIAL SEQUENCES
# ============================================================

X_sequences = []
y_sequences = []

months = []
customer_ids = []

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

        months.append(
            df.loc[current, "month"]
        )

        customer_ids.append(customer_id)

X = np.asarray(
    X_sequences, dtype=np.float32
)

y = np.asarray(
    y_sequences, dtype=np.float32
).reshape(-1, 1)

months = np.asarray(months)

customer_ids = np.asarray(customer_ids)

print("Sequence shape:", X.shape)


# ============================================================
# 15.4 - CHRONOLOGICAL DATA SPLIT
# ============================================================

train_mask = months <= 15

val_mask = (
    (months > 15) & (months <= 18)
)

test_mask = months > 18

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 15.5 - POSITIONAL ENCODING
# ============================================================

@keras.utils.register_keras_serializable(package="Arth")
class PositionalEncoding(layers.Layer):

    def __init__(self, sequence_length, d_model, **kwargs):

        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.d_model = d_model

        positions = np.arange(
            sequence_length
        )[:, np.newaxis]

        dimensions = np.arange(
            d_model
        )[np.newaxis, :]

        angles = positions / np.power(
            10000,
            (2 * (dimensions // 2)) / d_model
        )

        encoding = np.zeros(
            (sequence_length, d_model)
        )

        encoding[:, 0::2] = np.sin(
            angles[:, 0::2]
        )

        encoding[:, 1::2] = np.cos(
            angles[:, 1::2]
        )

        self.encoding = tf.constant(
            encoding[np.newaxis, :, :],
            dtype=tf.float32
        )

    def call(self, inputs):

        return inputs + tf.cast(
            self.encoding, inputs.dtype
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length": self.sequence_length,
            "d_model": self.d_model
        })

        return config


# ============================================================
# 15.6 - TRANSFORMER ENCODER BLOCK
# ============================================================

def transformer_encoder(
    inputs,
    d_model=32,
    num_heads=4,
    ff_dim=64,
    dropout=0.1
):

    # Multi-head self-attention

    attention = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout
    )(inputs, inputs)

    attention = layers.Dropout(
        dropout
    )(attention)

    # First residual connection

    x = layers.Add()([
        inputs, attention
    ])

    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    # Feed-forward network

    ff = layers.Dense(
        ff_dim,
        activation="relu"
    )(x)

    ff = layers.Dropout(
        dropout
    )(ff)

    ff = layers.Dense(
        d_model
    )(ff)

    # Second residual connection

    x = layers.Add()([x, ff])

    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    return x


# ============================================================
# 15.7 - BUILD COMPLETE TRANSFORMER MODEL
# ============================================================

d_model = 32

inputs = keras.Input(
    shape=(
        sequence_length,
        X_train.shape[2]
    )
)

# Project financial features into embedding space

x = layers.Dense(d_model)(inputs)

# Add temporal position information

x = PositionalEncoding(
    sequence_length,
    d_model
)(x)

# Transformer encoder blocks

x = transformer_encoder(x)

x = transformer_encoder(x)

# Convert sequence into forecasting representation

x = layers.Flatten()(x)

x = layers.Dense(
    64, activation="relu"
)(x)

x = layers.Dropout(0.1)(x)

x = layers.Dense(
    32, activation="relu"
)(x)

outputs = layers.Dense(1)(x)

model = keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="Arth_Transformer"
)

model.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=0.001,
        clipnorm=1.0
    ),

    loss="mse",

    metrics=["mae"]
)

model.summary()


# ============================================================
# 15.8 - MODEL TRAINING AND EARLY STOPPING
# ============================================================

callbacks = [

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    ),

    keras.callbacks.ModelCheckpoint(
        "models/transformer_forecaster.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_val, y_val
    ),

    epochs=30,

    batch_size=512,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# 15.9 - MODEL EVALUATION
# ============================================================

predictions = model.predict(
    X_test,
    batch_size=512
)

predictions = target_scaler.inverse_transform(
    predictions
).ravel()

predictions = np.maximum(
    predictions, 0
)

actual = target_scaler.inverse_transform(
    y_test
).ravel()

results = {

    "Model": "Transformer",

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
}

print("\nTRANSFORMER PERFORMANCE")

for key, value in results.items():

    print(key, ":", value)


# ============================================================
# 15.10 - COMPARE WITH PREVIOUS MODELS
# ============================================================

previous = pd.read_csv(
    "reports/deep_forecasting/leaderboard.csv"
)

previous = previous[
    previous["Model"] != "Transformer"
]

leaderboard = pd.concat(

    [
        previous,
        pd.DataFrame([results])
    ],

    ignore_index=True
)

leaderboard = leaderboard.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nFINAL DEEP LEARNING LEADERBOARD")

print(
    leaderboard.round(4).to_string(
        index=False
    )
)


# ============================================================
# 15.11 - SAVE PREDICTIONS AND REPORTS
# ============================================================

prediction_df = pd.DataFrame({

    "customer_id": customer_ids[test_mask],

    "month": months[test_mask],

    "actual_revenue": actual,

    "Transformer": predictions
})

prediction_df.to_csv(
    "reports/transformer/predictions.csv",
    index=False
)

leaderboard.to_csv(
    "reports/transformer/final_leaderboard.csv",
    index=False
)

pd.DataFrame(history.history).to_csv(
    "reports/transformer/training_history.csv",
    index=False
)

model.save(
    "models/transformer_forecaster.keras"
)


# ============================================================
# 15.12 - VISUALISATION
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11),
    layout="constrained"
)

# Graph 1 - Learning curve

axes[0, 0].plot(
    history.history["loss"],
    label="Training Loss"
)

axes[0, 0].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

axes[0, 0].set_title(
    "Transformer Learning Curve"
)

axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("MSE")
axes[0, 0].legend()


# Graph 2 - Model comparison

axes[0, 1].bar(
    leaderboard["Model"],
    leaderboard["RMSE"]
)

axes[0, 1].set_title(
    "Deep Learning Model Comparison"
)

axes[0, 1].set_ylabel("RMSE (INR)")

axes[0, 1].tick_params(
    axis="x", rotation=20
)


# Graph 3 - Actual vs predicted

axes[1, 0].scatter(
    actual,
    predictions,
    alpha=0.1,
    s=5
)

limits = [
    min(actual.min(), predictions.min()),
    max(actual.max(), predictions.max())
]

axes[1, 0].plot(
    limits, limits, "r--"
)

axes[1, 0].set_title(
    "Actual vs Predicted Revenue"
)

axes[1, 0].set_xlabel("Actual Revenue")
axes[1, 0].set_ylabel("Predicted Revenue")


# Graph 4 - Monthly forecast

monthly = prediction_df.groupby("month")[
    ["actual_revenue", "Transformer"]
].mean()

monthly.plot(
    ax=axes[1, 1],
    marker="o"
)

axes[1, 1].set_title(
    "Transformer Monthly Revenue Forecast"
)

axes[1, 1].set_ylabel("Revenue (INR)")

plt.savefig(
    "reports/transformer/transformer_results.png",
    dpi=300
)

print("\n" + "=" * 50)
print("STEP 15 COMPLETED SUCCESSFULLY")
print("=" * 50)

plt.show()
