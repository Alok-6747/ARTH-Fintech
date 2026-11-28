# ARTH final integration
Copy these additions into the existing AIN folder alongside arth_16_main.py. Keep existing models, reports and data. Use the same Python environment that trained the models; install only missing dependencies. Load only trusted local pickle files.

PowerShell commands (adjust Python executable if needed):

    python -m pip install -r requirements-final.txt
    python -m unittest test_arth_final -v
    python arth_19_validation.py
    python -m streamlit run arth_21_dashboard.py

In another terminal, optional API:

    python -m uvicorn arth_20_api:app --host 127.0.0.1 --port 8000

API docs: http://127.0.0.1:8000/docs

The live forecast uses the existing linear regression model with observed monthly history; deep model results are displayed from saved reports, not served live. SHAP is optional via shap_explanation; the dashboard uses coherent scenario sensitivity, not SHAP. No model retraining. Synthetic defaults and historical revenue are simulated. The 7% threshold was selected on the original test set; independent validation is required. Profitability is the original simplified annual exposure calculation, not a full amortizing cash-flow valuation. Association rules and cluster profiles are descriptive, not causal. Do not expose this unauthenticated local service publicly or use it for real lending.
