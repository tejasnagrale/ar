import streamlit as st
import joblib
import pandas as pd

# Set up the title and description
st.title("🚚 Smart Logistics Delay Predictor")
st.write("""
This app predicts whether a logistics shipment will face a **Logistics Delay** 
based on environmental and operational factors.
""")

# Load the pre-trained Logistic Regression model
@st.cache_resource
def load_model():
    return joblib.load('logistic.sav')

model = load_model()

st.subheader("Input Features")

# Input fields matching the features used to train the model
temperature = st.number_input("Temperature (°C)", min_value=-50.0, max_value=60.0, value=25.0, step=0.1)
waiting_time = st.number_input("Waiting Time (minutes)", min_value=0, max_value=1440, value=30, step=1)
user_transaction_amount = st.number_input("User Transaction Amount ($)", min_value=0.0, max_value=100000.0, value=300.0, step=1.0)
asset_utilization = st.number_input("Asset Utilization (%)", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
demand_forecast = st.number_input("Demand Forecast", min_value=0, max_value=10000, value=200, step=1)

# Create a dictionary for the input features
input_data = {
    'Temperature': temperature,
    'Waiting_Time': waiting_time,
    'User_Transaction_Amount': user_transaction_amount,
    'Asset_Utilization': asset_utilization,
    'Demand_Forecast': demand_forecast
}

# Convert to DataFrame to maintain column order / names
features_df = pd.DataFrame([input_data])

st.subheader("Prediction")
if st.button("Predict Delay"):
    prediction = model.predict(features_df)[0]
    prediction_proba = model.predict_proba(features_df)[0]
    
    if prediction == 1:
        st.error(f"🚨 Prediction: Delayed (Probability: {prediction_proba[1]:.2%})")
    else:
        st.success(f"✅ Prediction: On Time (Probability: {prediction_proba[0]:.2%})")
