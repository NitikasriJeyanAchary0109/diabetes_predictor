import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Diabetes Progression Predictor",
    page_icon="🩺",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("diabetes.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #020617;
}
.card {
    background-color: #020617;
    padding: 35px;
    border-radius: 16px;
    box-shadow: 0px 0px 25px rgba(16,185,129,0.35);
}
.title {
    text-align: center;
    font-size: 36px;
    color: #10b981;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #a7f3d0;
    margin-bottom: 25px;
}
.result {
    color: #facc15;
    font-size: 28px;
    text-align: center;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='title'>🩺 Diabetes Progression Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Enter patient health indicators</div>", unsafe_allow_html=True)

# ---------------- INPUTS ----------------
age = st.number_input("Age", value=0.0)
sex = st.number_input("Sex (encoded)", value=0.0)
bmi = st.number_input("BMI", value=0.0)
bp = st.number_input("Blood Pressure", value=0.0)
s1 = st.number_input("S1", value=0.0)
s2 = st.number_input("S2", value=0.0)
s3 = st.number_input("S3", value=0.0)
s4 = st.number_input("S4", value=0.0)
s5 = st.number_input("S5", value=0.0)
s6 = st.number_input("S6", value=0.0)

# ---------------- PREDICTION ----------------
if st.button("🔮 Predict Diabetes Progression"):
    input_data = np.array([[
        age, sex, bmi, bp, s1, s2, s3, s4, s5, s6
    ]])

    prediction = model.predict(input_data)[0]

    st.markdown(
        f"<div class='result'>Predicted Disease Progression Score: {prediction:.2f}</div>",
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)
