import pickle
import pandas as pd

pipe = pickle.load(open('model.pkl','rb'))
cols=['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
row = ['Female',0,'No','No',12,'No','No','DSL','No','No','No','No','No','No','Month-to-month','No','Electronic check',29.85,29.85]
df = pd.DataFrame([row], columns=cols)
print(df.dtypes)
print(df)
print("--- predicting ---")
print(pipe.predict(df))
