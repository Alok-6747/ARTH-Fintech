
# ============================================================
# ARTH - INTEGRATED FINANCIAL INTELLIGENCE ENGINE
# ============================================================

import numpy as np
import pandas as pd
import joblib
import json

from pathlib import Path
from dataclasses import dataclass, asdict

ROOT = Path(__file__).resolve().parent

# ============================================================
# 1. FINANCIAL POLICY CONFIGURATION
# ============================================================

@dataclass
class LendingPolicy:

    pd_threshold: float = 0.07
    minimum_dscr: float = 1.25
    lgd: float = 0.60
    funding_rate: float = 0.10
    operating_cost_rate: float = 0.02


# ============================================================
# 2. CUSTOMER APPLICATION STRUCTURE
# ============================================================

@dataclass
class LoanApplication:

    business_type: str
    monthly_revenue: float
    operating_expenses: float
    existing_emi: float
    cash_reserves: float
    requested_loan: float
    credit_score: int
    business_age: float
    loan_tenure: int
    annual_interest_rate: float
    past_late_payments: int


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

def validate_application(app):

    for key, value in asdict(app).items():

        if key == "business_type":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Business type is required")
            continue

        if not np.isfinite(value):
            raise ValueError(f"{key} must be finite")

        if value < 0:
            raise ValueError(f"{key} cannot be negative")

    if app.monthly_revenue <= 0:
        raise ValueError("Revenue must be positive")

    if app.requested_loan <= 0:
        raise ValueError("Loan amount must be positive")

    if app.loan_tenure <= 0:
        raise ValueError("Loan tenure must be positive")

    if not 300 <= app.credit_score <= 900:
        raise ValueError("Invalid credit score")

    if not 0 <= app.annual_interest_rate < 1:
        raise ValueError("Use decimal interest rate, e.g. 0.18")


# ============================================================
# 4. FINANCIAL FEATURE ENGINEERING
# ============================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def calculate_emi(principal, annual_rate, tenure):

    r = annual_rate / 12

    if r == 0:
        return principal / tenure

    return (
        principal * r * (1 + r)**tenure
        / ((1 + r)**tenure - 1)
    )


def build_features(app):

    validate_application(app)

    features = asdict(app)

    revenue = app.monthly_revenue
    expenses = app.operating_expenses
    profit = revenue - expenses

    proposed_emi = calculate_emi(
        app.requested_loan,
        app.annual_interest_rate,
        app.loan_tenure
    )

    total_emi = app.existing_emi + proposed_emi

    features.update({

        "monthly_revenue_missing": 0,
        "credit_score_missing": 0,
        "cash_reserves_missing": 0,

        "operating_profit": profit,

        "profit_margin":
            safe_divide(profit, revenue),

        "debt_burden":
            safe_divide(app.existing_emi, profit),

        "monthly_surplus":
            profit - app.existing_emi,

        "reserve_coverage":
            safe_divide(app.cash_reserves, expenses),

        "loan_to_annual_revenue":
            safe_divide(app.requested_loan, revenue * 12),

        "proposed_emi": proposed_emi,

        "total_monthly_emi": total_emi,

        "dscr_proxy":
            safe_divide(profit, total_emi),

        "post_loan_surplus":
            profit - total_emi

    })

    return pd.DataFrame([features])


# ============================================================
# 5. INTEGRATED CREDIT INTELLIGENCE CLASS
# ============================================================

class ArthCreditEngine:

    def __init__(self, policy=None):

        self.policy = policy or LendingPolicy()

        self.model = joblib.load(
            ROOT / "models/calibrated_credit_model.pkl"
        )

        self.required_features = list(
            self.model.feature_names_in_
        )

        print("ARTH Credit Engine initialized")
        print("Required features:", len(self.required_features))


    # --------------------------------------------------------
    # 6. PROBABILITY OF DEFAULT
    # --------------------------------------------------------

    def predict_default(self, features):

        missing = set(self.required_features) - set(features.columns)

        if missing:
            raise ValueError(f"Missing features: {missing}")

        X = features[self.required_features]

        default_index = list(self.model.classes_).index(1)

        pd_value = self.model.predict_proba(X)[0, default_index]

        return float(pd_value)


    # --------------------------------------------------------
    # 7. RISK-ADJUSTED PROFITABILITY
    # --------------------------------------------------------

    def calculate_profitability(self, app, pd_value):

        policy = self.policy

        ead = app.requested_loan

        expected_loss = (
            pd_value * policy.lgd * ead
        )

        interest_income = (
            ead
            * app.annual_interest_rate
            * (1 - pd_value)
        )

        funding_cost = ead * policy.funding_rate

        operating_cost = ead * policy.operating_cost_rate

        expected_profit = (
            interest_income
            - funding_cost
            - operating_cost
            - expected_loss
        )

        expected_roi = expected_profit / ead

        return {

            "exposure_at_default": ead,
            "loss_given_default": policy.lgd,
            "expected_credit_loss": expected_loss,
            "expected_interest_income": interest_income,
            "funding_cost": funding_cost,
            "operating_cost": operating_cost,
            "expected_profit": expected_profit,
            "expected_roi": expected_roi

        }


    # --------------------------------------------------------
    # 8. UNIFIED LENDING DECISION POLICY
    # --------------------------------------------------------

    def lending_decision(self, pd_value, dscr, profit):

        reasons = []

        if profit <= 0:

            reasons.append("Negative risk-adjusted profitability")

            return "Reject", reasons

        if pd_value > self.policy.pd_threshold:

            reasons.append("PD exceeds simulated policy threshold")

        if not np.isfinite(dscr):

            reasons.append("Repayment capacity unavailable")

        elif dscr < self.policy.minimum_dscr:

            reasons.append("Insufficient repayment capacity")

        if reasons:
            return "Manual Review", reasons

        return "Approve", [
            "Positive expected profitability",
            "PD within simulated policy threshold",
            "Adequate repayment capacity"
        ]


    # --------------------------------------------------------
    # 9. REVENUE STRESS TESTING
    # --------------------------------------------------------

    def stress_test(self, app, features):

        total_emi = float(features["total_monthly_emi"].iloc[0])

        results = []

        for shock in [0, 0.10, 0.20, 0.30, 0.40]:

            stressed_revenue = (
                app.monthly_revenue * (1 - shock)
            )

            stressed_profit = (
                stressed_revenue - app.operating_expenses
            )

            stressed_dscr = safe_divide(
                stressed_profit,
                total_emi
            )

            results.append({

                "revenue_decline_pct": shock * 100,
                "stressed_revenue": stressed_revenue,
                "stressed_profit": stressed_profit,
                "stressed_dscr": stressed_dscr,
                "post_loan_surplus":
                    stressed_profit - total_emi,
                "repayment_capacity":
                    "Adequate" if stressed_dscr >= 1
                    else "Insufficient"

            })

        return results


    # --------------------------------------------------------
    # 10. COMPLETE APPLICATION ASSESSMENT
    # --------------------------------------------------------

    def assess(self, app):

        features = build_features(app)

        pd_value = self.predict_default(features)

        finance = self.calculate_profitability(
            app, pd_value
        )

        dscr = float(features["dscr_proxy"].iloc[0])

        decision, reasons = self.lending_decision(
            pd_value,
            dscr,
            finance["expected_profit"]
        )

        return {

            "application": asdict(app),

            "financial_health": {

                "operating_profit":
                    float(features["operating_profit"].iloc[0]),

                "profit_margin":
                    float(features["profit_margin"].iloc[0]),

                "proposed_emi":
                    float(features["proposed_emi"].iloc[0]),

                "total_monthly_emi":
                    float(features["total_monthly_emi"].iloc[0]),

                "dscr_proxy": dscr,

                "post_loan_surplus":
                    float(features["post_loan_surplus"].iloc[0])

            },

            "credit_risk": {

                "probability_of_default": pd_value,

                "policy_threshold": self.policy.pd_threshold

            },

            "profitability": finance,

            "decision": decision,

            "decision_reasons": reasons,

            "stress_test": self.stress_test(app, features)

        }


# ============================================================
# 11. TEST APPLICATION
# ============================================================

if __name__ == "__main__":

    application = LoanApplication(

        business_type="Retail",
        monthly_revenue=800000,
        operating_expenses=560000,
        existing_emi=40000,
        cash_reserves=600000,
        requested_loan=1000000,
        credit_score=750,
        business_age=6,
        loan_tenure=24,
        annual_interest_rate=0.18,
        past_late_payments=1

    )

    engine = ArthCreditEngine()

    result = engine.assess(application)

    # ========================================================
    # 12. DISPLAY RESULTS
    # ========================================================

    print("\n========== ARTH CREDIT ASSESSMENT ==========")

    print(json.dumps(result, indent=4))

    print("\n========== STRESS TEST ==========")

    print(
        pd.DataFrame(result["stress_test"])
        .round(2)
        .to_string(index=False)
    )

    # ========================================================
    # 13. EXPORT ASSESSMENT
    # ========================================================

    output_dir = ROOT / "reports/integrated"

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "credit_assessment.json", "w") as f:

        json.dump(result, f, indent=4, allow_nan=False)

    pd.DataFrame(result["stress_test"]).to_csv(
        output_dir / "stress_test.csv",
        index=False
    )

    print("\nAssessment saved successfully.")
