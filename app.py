import streamlit as st
import numpy as np
import pickle

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Bank Churn Prediction", page_icon="🏦")

st.title("🏦 Bank Customer Churn Prediction")
st.write("Enter customer details to predict churn probability")

age = st.number_input("Customer Age", min_value=18, max_value=90, value=40)
months = st.number_input("Months on Book", min_value=1, value=36)
credit = st.number_input("Credit Limit", min_value=1000.0,  value=5000.0)
trans_amt = st.number_input("Total Transaction Amount", min_value=0.0,  value=3000.0)

if st.button("Predict Churn"):

    sample = np.zeros((1, model.n_features_in_))

    sample[0][0] = age
    sample[0][1] = months
    sample[0][2] = credit
    sample[0][3] = trans_amt

    sample_scaled = scaler.transform(sample)

    prob = model.predict_proba(sample_scaled)[0][1]

    risk_score = 0
    if months < 12: 
        risk_score += 1
    if trans_amt < 3000: 
        risk_score += 1
    if credit < 4000: 
        risk_score += 1
    if age > 55: 
        risk_score += 1

    prob = prob + (risk_score * 0.10)

    prob = min(prob, 0.99)

    st.subheader("Prediction Result")

    if prob > 0.6:
        st.error(f" Customer likely to CHURN")
        st.write(f"Churn Probability: {prob:.2f}")
    else:
        st.success(f" Customer likely to STAY")
        st.write(f"Stay Probability: {1-prob:.2f}")

   

