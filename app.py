import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/student_model.pkl")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Predictor")

st.markdown(
"""
Predict a student's **Math Score**
using a trained **Random Forest Machine Learning Model**.
"""
)
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["female", "male"])

    race = st.selectbox(
        "Race/Ethnicity",
        ["group A", "group B", "group C", "group D", "group E"]
    )

    lunch = st.selectbox(
        "Lunch",
        ["standard", "free/reduced"]
    )

with col2:
    education = st.selectbox(
        "Parental Education",
        [
            "some high school",
            "high school",
            "some college",
            "associate's degree",
            "bachelor's degree",
            "master's degree"
        ]
    )

    prep = st.selectbox(
        "Test Preparation",
        ["none", "completed"]
    )

    reading = st.slider(
    "Reading Score",
    0,
    100,
    70
    )

    writing = st.slider(
        "Writing Score",
        0,
        100,
        70
    )

if st.button("Predict"):

    new_student = pd.DataFrame({
        "gender": [gender],
        "race/ethnicity": [race],
        "parental level of education": [education],
        "lunch": [lunch],
        "test preparation course": [prep],
        "reading score": [reading],
        "writing score": [writing]
    })

    prediction = model.predict(new_student)

    score = prediction[0]

    st.metric(
        "Predicted Math Score",
        f"{score:.1f}"
    )

    if score >= 90:
        st.success("🌟 Excellent Performance!")

    elif score >= 75:
        st.info("👍 Good Performance!")

    elif score >= 50:
        st.warning("📚 Average Performance")

    else:
        st.error("⚠️ Needs Improvement")

    st.subheader("Student Information")

    st.dataframe(new_student)

