# ============================================================
# 18 - APPLICATION-LEVEL MODEL SENSITIVITY
# ============================================================
from dataclasses import replace
from arth_16_main import build_features

def sensitivity(app,engine):
    base=engine.predict_default(build_features(app))
    scenarios={'Revenue -10%':{'monthly_revenue':app.monthly_revenue*.9},'Expenses +10%':{'operating_expenses':app.operating_expenses*1.1},'Credit score -30':{'credit_score':max(300,app.credit_score-30)},'Reserves -20%':{'cash_reserves':app.cash_reserves*.8},'Loan +10%':{'requested_loan':app.requested_loan*1.1}}
    rows=[]
    for name,changes in scenarios.items():
        p=engine.predict_default(build_features(replace(app,**changes)))
        rows.append({'scenario':name,'pd':p,'delta_pd_pp':100*(p-base)})
    return sorted(rows,key=lambda x:abs(x['delta_pd_pp']),reverse=True)

# Optional model-agnostic SHAP on the calibrated model's actual output.
def shap_explanation(app,engine,background):
    import shap
    import pandas as pd
    cols=engine.required_features
    bg=background[cols].copy()
    # Encode categorical values as integer indices for KernelExplainer.
    categories={c:list(bg[c].dropna().unique()) for c in cols if not pd.api.types.is_numeric_dtype(bg[c])}
    x=build_features(app)[cols].copy()
    for c,values in categories.items():
        if x[c].iloc[0] not in values: raise ValueError('Unknown category for SHAP: '+c)
        mapping={v:i for i,v in enumerate(values)}
        bg[c]=bg[c].map(mapping); x[c]=x[c].map(mapping)
    bg=bg.fillna(bg.median()).sample(min(30,len(bg)),random_state=42)
    def predict(a):
        frame=pd.DataFrame(a,columns=cols)
        for c,values in categories.items(): frame[c]=frame[c].map(dict(enumerate(values)))
        return engine.model.predict_proba(frame)[:,list(engine.model.classes_).index(1)]
    explainer=shap.KernelExplainer(predict,bg.to_numpy(dtype=float))
    values=explainer.shap_values(x.to_numpy(dtype=float),nsamples=200)
    return pd.DataFrame({'feature':cols,'shap_pd':values[0]})
