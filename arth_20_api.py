# ============================================================
# 20 - LOCAL FASTAPI SERVICE
# ============================================================
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from functools import lru_cache
from arth_16_main import LoanApplication,ArthCreditEngine
from arth_17_intelligence import assess,forecast
import math
app=FastAPI(title='ARTH Research API')
class Application(BaseModel):
    business_type:str
    monthly_revenue:float
    operating_expenses:float
    existing_emi:float
    cash_reserves:float
    requested_loan:float
    credit_score:int
    business_age:float
    loan_tenure:int
    annual_interest_rate:float
    past_late_payments:int
class History(BaseModel):
    revenues:list[float]
    last_month:int
@lru_cache(maxsize=1)
def engine(): return ArthCreditEngine()
def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x): return None
    return x
@app.get('/health')
def health(): return {'status':'running','scope':'synthetic research prototype'}
@app.post('/assess')
def assessment(body:Application):
    try: return clean(assess(LoanApplication(**body.model_dump()),engine=engine()))
    except ValueError as e: raise HTTPException(422,str(e))
    except FileNotFoundError: raise HTTPException(503,'Required model or report missing')
@app.post('/forecast')
def predict(body:History):
    try: return clean(forecast(body.revenues,body.last_month))
    except ValueError as e: raise HTTPException(422,str(e))
    except FileNotFoundError: raise HTTPException(503,'Forecast model missing')
