import numpy as np
import pandas as pd

data = {
    "customer_id": ["A", "B", "C"],
    "monthly_revenue": [500000, 800000, 1200000],
    "operating_expenses": [400000, 700000, 900000],
    "existing_emi": [20000, 70000, 100000],
    "cash_reserves": [300000, 100000, 500000],
    "requested_loan": [500000, 800000, 1500000],
    "credit_score": [740, 690, 710],
    "business_age": [5, 2, 7]
}

df = pd.DataFrame(data)
df

#FEATURES
df["Operating Profit"] = df["monthly_revenue"] - df["operating_expenses"]
df["Operating Profit Margin"] = df["Operating Profit"]*100/ df["monthly_revenue"]
df["Existing Debt"] = df["existing_emi"]/df["Operating Profit"]
df["Monthly cash surplus"] = df["Operating Profit"] - df["existing_emi"]
df["Cash Reserves coverage"] = df["cash_reserves"] / df["operating_expenses"]

print (df["Operating Profit"])
print (df["Operating Profit Margin"])
print (df["Existing Debt"])
print (df["Monthly cash surplus"])
print (df["Cash Reserves coverage"])