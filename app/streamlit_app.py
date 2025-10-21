import streamlit as st
import pandas as pd
import joblib
import sys
from pathlib import Path

# Add the project root folder to sys.path so Python can find `src`
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR

MODEL_PATH = MODELS_DIR / 'loan_rf_pipeline.joblib'

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")
st.title('🏦 Loan Approval Predictor')
st.write('Fill in the applicant information below to get the predicted probability of loan approval.')

st.markdown("---")  # horizontal line

# Use columns to organize inputs neatly
col1, col2, col3 = st.columns(3)

with col1:
    Gender = st.selectbox('Gender', ['Male','Female'])
    Married = st.selectbox('Married', ['Yes','No'])
    Dependents = st.selectbox('Dependents', ['0','1','2','3+'])
    Education = st.selectbox('Education', ['Graduate','Not Graduate'])

with col2:
    Self_Employed = st.selectbox('Self Employed', ['Yes','No'])
    ApplicantIncome = st.slider('Applicant Income', min_value=0, max_value=100000, step=500)
    CoapplicantIncome = st.slider('Coapplicant Income', min_value=0, max_value=50000, step=500)
    LoanAmount = st.slider('Loan Amount', min_value=0, max_value=1000, step=10)

with col3:
    Loan_Amount_Term = st.slider('Loan Term (days)', min_value=0, max_value=5000, step=30)
    Credit_History = st.selectbox('Credit History', [0.0, 1.0])
    Property_Area = st.selectbox('Property Area', ['Urban','Semiurban','Rural'])

st.markdown("---")

if st.button('Predict', type="primary"):
    # Create dataframe in the order expected by pipeline
    input_df = pd.DataFrame([{
        'Loan_ID': 'LP001',  # dummy value to satisfy pipeline
        'Gender': Gender,
        'Married': Married,
        'Dependents': Dependents,
        'Education': Education,
        'Self_Employed': Self_Employed,
        'ApplicantIncome': ApplicantIncome,
        'CoapplicantIncome': CoapplicantIncome,
        'LoanAmount': LoanAmount,
        'Loan_Amount_Term': Loan_Amount_Term,
        'Credit_History': Credit_History,
        'Property_Area': Property_Area
    }])

    model = joblib.load(MODEL_PATH)
    prob = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")
    st.write(f"Predicted probability of approval: **{prob:.2f}**")

    # Show a progress bar
    st.progress(prob)

    # Show message based on probability
    if prob >= 0.5:
        st.success("🎉 This loan is likely to be approved!")
    else:
        st.error("⚠️ This loan is less likely to be approved.")
