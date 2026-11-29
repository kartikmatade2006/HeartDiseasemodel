
import streamlit as st
import pandas as pd
import joblib

# Load trained model and preprocessing files
model = joblib.load("SVM_heart.pkl")
scaler = joblib.load("scaler (1).pkl")
column = joblib.load("columns.pkl")

st.title("Heart Disease Prediction By Kartik")
st.markdown("Provide The Following Details")

Age = st.slider("Age", 18, 100, 40)
Sex = st.selectbox("Sex", ["M", "F"])
RestingBP = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
ChestPainType = st.selectbox(
    "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"]
)
Cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
FastingBS = st.selectbox("Fasting Blood Sugar > 120 (mg/dl)", [0, 1])

# Use the category names expected by your training data
RestingECG = st.selectbox(
    "Resting ECG", ["Normal", "LVH", "ST"]
)

MaxHR = st.slider("Max Heart Rate", 60, 220, 150)

ExerciseAngina = st.selectbox(
    "Exercise Induced Angina", ["N", "Y"]
)

Oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)

if st.button("Predict"):

    # Create input dictionary
    raw_input = {
        "Age": Age,
        "RestingBP": RestingBP,
        "Cholesterol": Cholesterol,
        "FastingBS": FastingBS,
        "MaxHR": MaxHR,
        "Oldpeak": Oldpeak,
        "Sex_" + Sex: 1,
        "ChestPainType_" + ChestPainType: 1,
        "RestingECG_" + RestingECG: 1,
        "ExerciseAngina_" + ExerciseAngina: 1
    }

    # Create DataFrame
    input_df = pd.DataFrame([raw_input])

    # Ensure the input columns match the training columns
    input_df = input_df.reindex(columns=column, fill_value=0)

    try:
        # Scale input features
        scaled_input = scaler.transform(input_df)

        # Predict
        prediction = model.predict(scaled_input)

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

    except Exception as e:
        st.error(f"Prediction error: {e}")

