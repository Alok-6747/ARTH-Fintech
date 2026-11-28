# ============================================================
# 17.1 - INTEGRATED CUSTOMER INTELLIGENCE
# ============================================================
import numpy as np
import pandas as pd
import joblib
from arth_16_main import ROOT, build_features, ArthCreditEngine

# ============================================================
# 17.2 - SEGMENTATION AND ASSOCIATION RULES
# ============================================================
def segment(app):
    a = joblib.load(ROOT/'models/customer_segmentation.pkl')
    x = build_features(app)[a['features']].copy()
    for c in a['log_features']:
        x[c] = np.log1p(x[c].where(x[c] > -1))
    z = a['scaler'].transform(a['imputer'].transform(x))
    return int(a['kmeans'].predict(z)[0])

def risk_patterns(app):
    x = build_features(app).iloc[0]
    flags = {'Low_Credit_Score':x.credit_score<650,'High_Credit_Score':x.credit_score>=750,
        'Low_DSCR':x.dscr_proxy<1,'Strong_DSCR':x.dscr_proxy>=1.5,
        'High_Debt':x.debt_burden>0.6,'Low_Debt':x.debt_burden<0.3,
        'Low_Liquidity':x.reserve_coverage<0.5,'Strong_Liquidity':x.reserve_coverage>=2,
        'Low_Margin':x.profit_margin<0.15,'High_Margin':x.profit_margin>=0.30,
        'Young_Business':x.business_age<=3,'Frequent_Late_Payments':x.past_late_payments>=3}
    rules = pd.read_csv(ROOT/'reports/association/default_risk_rules.csv')
    return rules[rules.risk_pattern.map(lambda p: all(flags.get(k,False) for k in p.split(' + ')))].to_dict('records')

# ============================================================
# 17.3 - ONE-MONTH REVENUE FORECAST
# ============================================================
def forecast(revenues, last_month):
    r = np.asarray(revenues,dtype=float)
    if len(r)<3 or not np.isfinite(r).all() or (r<0).any() or last_month<3:
        raise ValueError('Provide at least three valid monthly revenues and last month >= 3')
    m=last_month+1
    x=pd.DataFrame([dict(month=m,revenue_lag_1=r[-1],revenue_lag_2=r[-2],revenue_lag_3=r[-3],rolling_mean_3=r[-3:].mean(),rolling_std_3=r[-3:].std(ddof=1),month_sin=np.sin(2*np.pi*m/12),month_cos=np.cos(2*np.pi*m/12))])
    model=joblib.load(ROOT/'models/revenue_forecaster.pkl')
    return {'month':m,'predicted_revenue':float(model.predict(x[list(model.feature_names_in_)])[0]),'model':'Linear Regression','naive_baseline':float(r[-1])}

# ============================================================
# 17.4 - UNIFIED ASSESSMENT
# ============================================================
def assess(app, revenues=None, last_month=None, engine=None):
    from arth_18_explainability import sensitivity
    engine=engine or ArthCreditEngine()
    result=engine.assess(app)
    result['segment']=segment(app)
    result['risk_patterns']=risk_patterns(app)
    result['sensitivity']=sensitivity(app,engine)
    if revenues is not None:
        result['forecast']=forecast(revenues,last_month)
    return result
