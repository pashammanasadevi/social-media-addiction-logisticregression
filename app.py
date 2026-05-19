import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")
label_encoders = joblib.load("label_encoders.pkl")

st.set_page_config(
    page_title="Social Media Addiction Prediction",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Social Media Addiction Prediction")
st.write("Enter student details to predict whether the student is addicted to social media.")

# Input fields
age = st.number_input("Age", min_value=10, max_value=40, value=20)

gender = st.selectbox("Gender", ["Male", "Female"])
academic_level = st.selectbox("Academic Level", ["High School", "Undergraduate", "Graduate"])
country = st.text_input("Country", "India")

avg_daily_usage = st.number_input("Average Daily Usage Hours", min_value=0.0, max_value=24.0, value=4.0)
most_used_platform = st.selectbox(
    "Most Used Platform",
    ["Instagram", "TikTok", "Facebook", "WhatsApp", "YouTube", "Twitter", "Snapchat"]
)

affects_academic = st.selectbox("Does social media affect academic performance?", ["Yes", "No"])
sleep_hours = st.number_input("Sleep Hours Per Night", min_value=0.0, max_value=12.0, value=7.0)

mental_health_score = st.slider("Mental Health Score", 1, 10, 5)
relationship_status = st.selectbox("Relationship Status", ["Single", "In Relationship", "Complicated"])
conflicts = st.number_input("Conflicts Over Social Media", min_value=0, max_value=20, value=2)

# Create input dictionary
input_data = {
    "Age": age,
    "Gender": gender,
    "Academic_Level": academic_level,
    "Country": country,
    "Avg_Daily_Usage_Hours": avg_daily_usage,
    "Most_Used_Platform": most_used_platform,
    "Affects_Academic_Performance": affects_academic,
    "Sleep_Hours_Per_Night": sleep_hours,
    "Mental_Health_Score": mental_health_score,
    "Relationship_Status": relationship_status,
    "Conflicts_Over_Social_Media": conflicts
}

input_df = pd.DataFrame([input_data])

# Encode categorical columns safely
for col in input_df.select_dtypes(include=["object"]).columns:
    if col in label_encoders:
        le = label_encoders[col]

        # If new value is not present in training labels, use first known label
        input_df[col] = input_df[col].apply(
            lambda x: x if x in le.classes_ else le.classes_[0]
        )

        input_df[col] = le.transform(input_df[col])

# Add missing columns if any
for col in columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Keep same column order
input_df = input_df[columns]

if st.button("Predict Addiction"):
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Student is likely addicted to social media.")
    else:
        st.success("✅ Student is not likely addicted to social media.")