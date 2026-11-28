# ============================================================
# 21 - STREAMLIT FINANCIAL INTELLIGENCE DASHBOARD
# ============================================================
import streamlit as st
import pandas as pd
from arth_16_main import ROOT,LoanApplication,ArthCreditEngine
from arth_17_intelligence import assess,forecast
st.set_page_config(page_title='ARTH | Financial Intelligence',layout='wide')
st.title('ARTH | Financial Intelligence')
st.caption('Synthetic-data research prototype • Not for actual lending decisions')
@st.cache_resource
def engine(): return ArthCreditEngine()
a,b,c=st.tabs(['Loan assessment','Revenue forecasting','Model research'])
with a:
    with st.form('loan'):
        left,right=st.columns(2)
        with left:
            business=st.selectbox('Business type',['Retail','Manufacturing','Services','Restaurant','Wholesale'])
            revenue=st.number_input('Monthly revenue (INR)',min_value=1.,value=800000.)
            expenses=st.number_input('Monthly expenses (INR)',min_value=0.,value=560000.)
            emi=st.number_input('Existing EMI',min_value=0.,value=40000.)
            reserves=st.number_input('Cash reserves',min_value=0.,value=600000.)
            loan=st.number_input('Requested loan',min_value=1.,value=1000000.)
        with right:
            score=st.number_input('Credit score',300,900,750)
            age=st.number_input('Business age (years)',min_value=0.,value=6.)
            tenure=st.number_input('Tenure (months)',1,120,24)
            rate=st.number_input('Annual interest (%)',0.,99.,18.)
            late=st.number_input('Past late payments',min_value=0,value=1)
        submit=st.form_submit_button('Assess application')
    if submit:
        try: st.session_state.result=assess(LoanApplication(business,revenue,expenses,emi,reserves,loan,score,age,tenure,rate/100,late),engine=engine())
        except Exception as e: st.session_state.pop('result',None); st.error(str(e))
    if 'result' in st.session_state:
        r=st.session_state.result
        k=st.columns(4)
        k[0].metric('Decision',r['decision']); k[1].metric('Default probability',f"{r['credit_risk']['probability_of_default']:.2%}"); k[2].metric('DSCR',f"{r['financial_health']['dscr_proxy']:.2f}"); k[3].metric('Expected profit',f"₹{r['profitability']['expected_profit']:,.0f}")
        st.write(r['decision_reasons']); st.write('Customer cluster:',r['segment'])
        st.subheader('Revenue stress test'); stress=pd.DataFrame(r['stress_test']); st.line_chart(stress.set_index('revenue_decline_pct')['stressed_dscr']); st.dataframe(stress)
        st.subheader('Model sensitivity (percentage points)'); st.bar_chart(pd.DataFrame(r['sensitivity']).set_index('scenario')['delta_pd_pp'])
        st.subheader('Matched historical synthetic risk rules'); st.dataframe(pd.DataFrame(r['risk_patterns']))
with b:
    history=st.text_input('Monthly revenues, comma separated (oldest first)','600000,650000,690000'); month=st.number_input('Last observed month',min_value=3,value=24)
    if st.button('Forecast next month'):
        try:
            values=[float(v) for v in history.split(',')]; result=forecast(values,month); st.metric('Forecast',f"₹{result['predicted_revenue']:,.0f}"); st.write(result)
        except Exception as e: st.error(str(e))
with c:
    for name in ['ml/cv_model_comparison.csv','ml/tuned_model_comparison.csv','transformer/final_leaderboard.csv','finance/threshold_analysis.csv','clustering/customer_profiles.csv','validation/diagnostics.csv']:
        st.subheader(name)
        path=ROOT/'reports'/name
        if path.exists(): st.dataframe(pd.read_csv(path))
        else: st.caption('Report not available')
