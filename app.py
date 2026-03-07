# Streamlit UI
#import necessary libraries

import pickle
import streamlit as st 
import pandas as pd
import numpy as np


# loading cleaned dataset (using the file present in repo)
df = pd.read_csv("churn_cleaned.csv")
st.set_page_config(page_title="Customer Churn Prediction using Supervised Machine Learning",
                   page_icon="churnlogo.jpeg")


#title for the page
st.title("Customer Churn Prediction using Supervised Machine Learning")


#creating sidebar with image and title
with st.sidebar:
    st.title("Customer Churn Prediction")
    st.image("churnlogo.jpeg")


#input fields
# trained seq : gender, senior citizen, partner, dependents, Tenure, Photo Service, Multiple Lins, Internet Service , Online Security, Online Backup , Device Protection, Tech Support , Streaming TV, Streaming Movies , Contract , Paperless Billing , Payment Method , Monthly Charges , Total Charges
# Gender input
gender = st.radio("Gender", ["Female","Male"],horizontal=True)
# leave as string for the pipeline

# Senior Citizen input
SeniorCitizen = st.radio("Senior Citizen", ["No","Yes"],horizontal=True)
SeniorCitizen = 1 if SeniorCitizen=="Yes" else 0  # numeric column in dataset

# Partner input
Partner = st.radio("Partner", ["No","Yes"],horizontal=True)
# keep as string, pipeline will one-hot encode

# Dependents input
Dependents = st.radio("Dependents", ["No","Yes"],horizontal=True)
# keep as string

# Tenure input
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100)

# Phone Service input
PhoneService = st.radio("Phone Service", ["No","Yes"],horizontal=True)
# keep string

# Multiple Lines input
multi_options = ["No phone service","No","Yes"]
MultipleLines = st.selectbox("Multiple Lines", multi_options)
# keep string

# Internet Service input
internet_options = ["DSL","Fiber optic","No"]
InternetService = st.selectbox("Internet Service", internet_options)
# keep string

# Online Security input
OnlineSecurity = st.selectbox("Online Security", ["No","Yes","No internet service"])
# keep string

# Online Backup input
OnlineBackup = st.selectbox("Online Backup", ["No","Yes","No internet service"])
# keep string

# Device Protection input
DeviceProtection = st.selectbox("Device Protection", ["No","Yes","No internet service"])
# keep string

# Tech Support input
TechSupport = st.selectbox("Tech Support", ["No","Yes","No internet service"])
# keep string

# Streaming TV input
StreamingTV = st.selectbox("Streaming TV", ["No","Yes","No internet service"])
# keep string

# Streaming Movies input
StreamingMovies = st.selectbox("Streaming Movies", ["No","Yes","No internet service"])
# keep string

# Contract input
contract_options = ["Month-to-month","One year","Two year"]
Contract = st.selectbox("Contract Type", contract_options)
# keep string

# Paperless Billing input
PaperlessBilling = st.radio("Paperless Billing", ["No","Yes"],horizontal=True)
# keep string value to match training data

# Payment Method input
payment_options = [
"Electronic check",
"Mailed check",
"Bank transfer",
"Credit card"
]
PaymentMethod = st.selectbox("Payment Method", payment_options)
# keep string

# Monthly Charges input
MonthlyCharges = st.number_input("Monthly Charges")

# Total Charges input
TotalCharges = st.number_input("Total Charges")


# NEW DATA PREPARATION
# construct a dataframe row directly to preserve types
feature_names = ['gender','SeniorCitizen','Partner','Dependents','tenure',
                 'PhoneService','MultipleLines','InternetService','OnlineSecurity',
                 'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
                 'StreamingMovies','Contract','PaperlessBilling','PaymentMethod',
                 'MonthlyCharges','TotalCharges']
new_data = pd.DataFrame([{ 
    'gender': gender,
    'SeniorCitizen': SeniorCitizen,
    'Partner': Partner,
    'Dependents': Dependents,
    'tenure': tenure,
    'PhoneService': PhoneService,
    'MultipleLines': MultipleLines,
    'InternetService': InternetService,
    'OnlineSecurity': OnlineSecurity,
    'OnlineBackup': OnlineBackup,
    'DeviceProtection': DeviceProtection,
    'TechSupport': TechSupport,
    'StreamingTV': StreamingTV,
    'StreamingMovies': StreamingMovies,
    'Contract': Contract,
    'PaperlessBilling': PaperlessBilling,
    'PaymentMethod': PaymentMethod,
    'MonthlyCharges': MonthlyCharges,
    'TotalCharges': TotalCharges
}])

#columns for predict button
col1,col2=st.columns([1,2])

#model pipeline deserialization (includes preprocessing)
with open("model.pkl","rb") as file:
    model = pickle.load(file)

# we no longer need separate scaler or encoder; pipeline handles them

if col2.button("Customer Churn Prediction"):
    pred = model.predict(new_data)[0]
    if pred == 1:
        st.subheader(" ⚠️ Customer Will Churn")
    else:
        st.subheader("✅ Customer Will Stay")