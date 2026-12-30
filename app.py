import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

DATA_URL = "https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv"

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

@st.cache_resource
def train_model():
    data = pd.read_csv(DATA_URL)
    data = data.drop_duplicates().drop(columns=["Car_Name"])
    encoded = pd.get_dummies(data, drop_first=True, dtype=int)

    X = encoded.drop(columns=["Selling_Price"])
    y = encoded["Selling_Price"]

    model = LinearRegression()
    model.fit(X, y)
    return model, list(X.columns)

try:
    model, feature_columns = train_model()
except Exception as exc:
    st.error("The model could not be loaded. Please check the internet connection and try again.")
    st.exception(exc)
    st.stop()

st.title("🚗 Car Price Prediction")
st.write("Estimate a used car's selling price using a Linear Regression model.")
st.caption("Predicted price is an estimate in Indian lakh rupees (₹ lakh).")

with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        year = st.number_input("Manufacturing year", min_value=2000, max_value=2026, value=2020, step=1)
        present_price = st.number_input("Current ex-showroom price (₹ lakh)", min_value=0.1, max_value=500.0, value=8.0, step=0.1)
        kms_driven = st.number_input("Kilometres driven", min_value=0, max_value=1_000_000, value=30000, step=1000)
        owner = st.selectbox("Previous owners", [0, 1, 2, 3])
    with c2:
        fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
        seller_type = st.selectbox("Seller type", ["Dealer", "Individual"])
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

    submitted = st.form_submit_button("Predict selling price", type="primary")

if submitted:
    row = {
        "Year": year,
        "Present_Price": present_price,
        "Kms_Driven": kms_driven,
        "Owner": owner,
        "Fuel_Type_Diesel": int(fuel_type == "Diesel"),
        "Fuel_Type_Petrol": int(fuel_type == "Petrol"),
        "Seller_Type_Individual": int(seller_type == "Individual"),
        "Transmission_Manual": int(transmission == "Manual"),
    }
    input_df = pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)
    prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, prediction)
    st.success(f"Estimated selling price: ₹{prediction:.2f} lakh")
    st.info("This is an academic model estimate, not a guaranteed market price.")

st.divider()
st.markdown("**Model:** Linear Regression  |  **Dataset:** 299 records after duplicate removal")
