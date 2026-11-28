import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
n = 10000

revenue = rng.lognormal(np.log(500000), 0.45, n)
expense_ratio = rng.uniform(0.60, 0.95, n)
expenses = revenue * expense_ratio
profit = revenue - expenses

df = pd.DataFrame({
    "customer_id": np.arange(1, n + 1),
    "business_type": rng.choice(
        ["Retail", "Manufacturing", "Services",
         "Restaurant", "Wholesale"], n
    ),
    "monthly_revenue": revenue,
    "operating_expenses": expenses,
    "existing_emi": profit * rng.uniform(0, 0.85, n),
    "cash_reserves": expenses * rng.uniform(0.1, 3, n),
    "requested_loan": revenue * rng.uniform(0.5, 3, n),
    "credit_score": np.clip(
        rng.normal(700, 65, n), 300, 900
    ).astype(int),
    "business_age": rng.integers(1, 21, n),
    "loan_tenure": rng.choice([12, 24, 36, 48], n),
    "annual_interest_rate": rng.uniform(0.12, 0.24, n),
    "past_late_payments": rng.poisson(1.5, n)
})

df = df.round(2)

Path("data/raw").mkdir(parents=True, exist_ok=True)

df.to_csv("data/raw/customers.csv", index=False)

print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset saved successfully.")