# ============================================================
# 19 - REPRODUCIBLE DIAGNOSTICS (NOT EXTERNAL VALIDATION)
# ============================================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,brier_score_loss,average_precision_score
from arth_16_main import ROOT,ArthCreditEngine

def validate():
    engine=ArthCreditEngine()
    df=pd.read_csv(ROOT/'data/processed/customers_ml_ready.csv')
    cols=engine.required_features
    suspect=[c for c in cols if any(s in c.lower() for s in ('default','target','outcome','probability','risk_score')) or c in ('customer_id','pd')]
    if suspect: raise ValueError(f'Potential leakage: {suspect}')
    if df.customer_id.duplicated().any(): raise ValueError('Duplicate customer IDs')
    _,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.default)
    p=engine.model.predict_proba(test[cols])[:,list(engine.model.classes_).index(1)]
    result={'rows':len(test),'roc_auc':roc_auc_score(test.default,p),'brier':brier_score_loss(test.default,p),'average_precision':average_precision_score(test.default,p),'scope':'Original synthetic test split; previously used for policy selection, not independent validation'}
    out=ROOT/'reports/validation'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([result]).to_csv(out/'diagnostics.csv',index=False)
    return result
if __name__=='__main__': print(validate())
