import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

rng = np.random.default_rng(42)

customers = pd.read_csv("data/raw/customers.csv")

records = []

for row in customers.itertuples():

    base = row.monthly_revenue
    growth = rng.normal(0.008, 0.012)
    expense_ratio = row.operating_expenses / base

    for month in range(1, 25):

        seasonality = 1 + 0.12 * np.sin(
            2 * np.pi * month / 12
        )

        revenue = (
            base
            * (1 + growth)**month
            * seasonality
            * rng.lognormal(0, 0.08)
        )

        expenses = revenue * np.clip(
            expense_ratio + rng.normal(0, 0.02),
            0.50, 0.98
        )

        records.append({
            "customer_id": row.customer_id,
            "month": month,
            "revenue": revenue,
            "expenses": expenses,
            "operating_profit": revenue - expenses,
            "existing_emi": row.existing_emi
        })

df = pd.DataFrame(records)

df.to_csv(
    "data/raw/financial_history.csv",
    index=False
)

print("Financial history shape:", df.shape)

df = df.sort_values(
    ["customer_id", "month"]
).reset_index(drop=True)

group = df.groupby("customer_id")["revenue"]

df["revenue_lag_1"] = group.shift(1)
df["revenue_lag_2"] = group.shift(2)
df["revenue_lag_3"] = group.shift(3)

df["rolling_mean_3"] = group.transform(
    lambda x: x.shift(1).rolling(3).mean()
)

df["rolling_std_3"] = group.transform(
    lambda x: x.shift(1).rolling(3).std()
)

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

df = df.dropna().copy()

print(df.head())

features = [
    "month",
    "revenue_lag_1",
    "revenue_lag_2",
    "revenue_lag_3",
    "rolling_mean_3",
    "rolling_std_3",
    "month_sin",
    "month_cos"
]

train = df[df["month"] <= 18]
test = df[df["month"] > 18].copy()

X_train = train[features]
y_train = train["revenue"]

X_test = test[features]
y_test = test["revenue"]

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

test["predicted_revenue"] = predictions

mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nLINEAR REGRESSION PERFORMANCE")
print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)

baseline = X_test["revenue_lag_1"]

print(
    "Naive baseline MAE:",
    mean_absolute_error(y_test, baseline)
)

coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
})

print("\nRegression Coefficients:")
print(coefficients.to_string(index=False))

print("Intercept:", model.intercept_)


Path("reports/forecasting").mkdir(
    parents=True, exist_ok=True
)

fig, axes = plt.subplots(
    1, 2, figsize=(15, 6)
)

axes[0].scatter(
    y_test, predictions,
    alpha=0.1, s=5
)

limits = [
    min(y_test.min(), predictions.min()),
    max(y_test.max(), predictions.max())
]

axes[0].plot(limits, limits, "r--")
axes[0].set_xlabel("Actual Revenue")
axes[0].set_ylabel("Predicted Revenue")
axes[0].set_title("Actual vs Predicted Revenue")

monthly = test.groupby("month")[
    ["revenue", "predicted_revenue"]
].mean()

monthly.plot(
    ax=axes[1], marker="o"
)

axes[1].set_title("Average Monthly Revenue Forecast")
axes[1].set_ylabel("Revenue (INR)")

plt.tight_layout()

plt.savefig(
    "reports/forecasting/revenue_forecast.png",
    dpi=300
)

joblib.dump(
    model,
    "models/revenue_forecaster.pkl"
)

test.to_csv(
    "reports/forecasting/revenue_predictions.csv",
    index=False
)

coefficients.to_csv(
    "reports/forecasting/regression_coefficients.csv",
    index=False
)

print("\nForecasting engine completed successfully.")

plt.show()


