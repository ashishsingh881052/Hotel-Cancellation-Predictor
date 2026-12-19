import streamlit as st
import pandas as pd
import joblib

model = joblib.load("hotel_cancellation_xgb.joblib")
model_columns = joblib.load("model_columns.joblib")

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨")
st.title("🏨 Hotel Booking Cancellation Predictor")
st.write("Enter booking details below to predict cancellation risk.")

col1, col2 = st.columns(2)

with col1:
    hotel = st.selectbox("Hotel Type", ["City Hotel", "Resort Hotel"])
    lead_time = st.number_input("Lead Time (days before arrival)", min_value=0, max_value=750, value=60)
    adr = st.number_input("Average Daily Rate (ADR)", min_value=0.0, max_value=1000.0, value=100.0)
    total_of_special_requests = st.slider("Special Requests", 0, 5, 0)
    required_car_parking_spaces = st.slider("Parking Spaces Needed", 0, 5, 0)

with col2:
    market_segment = st.selectbox(
        "Market Segment",
        ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups", "Complementary", "Aviation"],
    )
    deposit_type = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
    customer_type = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])
    previous_cancellations = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=0)
    country = st.selectbox("Country Code", ["PRT", "GBR", "FRA", "ESP", "DEU", "USA", "IND", "Other"])

if st.button("Predict Cancellation Risk", type="primary"):
    input_df = pd.DataFrame(0, index=[0], columns=model_columns)

    for col_name, val in [
        ("lead_time", lead_time),
        ("adr", adr),
        ("total_of_special_requests", total_of_special_requests),
        ("required_car_parking_spaces", required_car_parking_spaces),
        ("previous_cancellations", previous_cancellations),
    ]:
        if col_name in input_df.columns:
            input_df[col_name] = val

    for col_name in [
        f"hotel_{hotel}",
        f"market_segment_{market_segment}",
        f"deposit_type_{deposit_type}",
        f"customer_type_{customer_type}",
        f"country_{country}",
    ]:
        if col_name in input_df.columns:
            input_df[col_name] = 1

    pred = model.predict(input_df)[0]
    risk_pct = model.predict_proba(input_df)[0][1] * 100

    st.subheader("Prediction Result")
    if pred == 1:
        st.error(f"⚠️ Likely to **CANCEL** ({risk_pct:.1f}% risk)")
    else:
        st.success(f"✅ Likely to **STAY** ({risk_pct:.1f}% cancellation risk)")
