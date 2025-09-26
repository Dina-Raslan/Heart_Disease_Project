import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained pipeline (model + preprocessing inside)
model = joblib.load("../models/final_model.pkl")   # change path if needed

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

# App title
st.title("Heart Disease Prediction App")
st.write("Enter patient data to predict the presence and severity of heart disease using the trained model.")

# User inputs
age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex", [0, 1])  # 0 = female, 1 = male
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure (trestbps)", 80, 200, 120)
chol = st.number_input("Cholesterol (chol)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", [0, 1])
restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate (thalach)", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.5, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

# Predict button
if st.button("Predict"):
    # Prepare input data
    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]], columns=[
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ])

    # Prediction (scaling/encoding already inside pipeline)
    prediction = model.predict(input_data)[0]

    # Show results
    st.subheader("Prediction Result")
    if prediction == 0:
        st.success("✅ No heart disease detected (Class 0).")
    else:
        st.warning(f"⚠️ Heart disease detected (Class {prediction}).")

    st.write("**Note:** Classes 1–4 indicate different levels of heart disease severity in the dataset.")
