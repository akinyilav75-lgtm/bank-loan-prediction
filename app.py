import streamlit as st
import pandas as pd
import joblib

# Load the saved model
saved_data = joblib.load("credit_default_model.joblib")

model = saved_data["model"]
scaler = saved_data["scaler"]
feature_columns = saved_data["feature_columns"]

# Application configuration
st.set_page_config(
    page_title="Credit Default Predictor",
    page_icon="🏦",
    layout="centered"
)

# Application heading
st.title("🏦 Credit Default Prediction System")

st.write(
    "Enter customer information to estimate "
    "the probability of credit card default."
)

st.divider()

# Customer information
st.subheader("Customer Information")

limit_bal = st.number_input(
    "Credit Limit",
    min_value=10000,
    max_value=1000000,
    value=50000,
    step=10000
)

sex = st.selectbox("Sex", [1, 2])

education = st.selectbox(
    "Education",
    [1, 2, 3, 4, 5, 6]
)

marriage = st.selectbox("Marital Status", [1, 2, 3])

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

st.info(
    "This first version uses the dataset's repayment "
    "history, billing and payment variables as well."
)

st.caption(
    "For the initial prototype, the remaining historical "
    "variables are set to zero. We will improve the input "
    "form to collect those values next."
)

if st.button("Predict Credit Default", type="primary"):

    # Create customer record
    customer = pd.DataFrame([{
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 0,
        "BILL_AMT2": 0,
        "BILL_AMT3": 0,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 0,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }])

    # Encode categorical variables
    customer = pd.get_dummies(
        customer,
        columns=["SEX", "EDUCATION", "MARRIAGE"],
        dtype=int
    )

    # Match training columns
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale customer information
    customer_scaled = scaler.transform(customer)

    # Predict probability
    probability = model.predict_proba(
        customer_scaled
    )[0][1]

    # Display result
    st.subheader("Prediction Result")

    st.metric(
        "Estimated Default Probability",
        f"{probability:.2%}"
    )

    if probability >= 0.50:
        st.error("Model classification: Potential Default")
    else:
        st.success("Model classification: No Default Predicted")

    st.caption(
        "This is an educational prototype, not a "
        "real credit approval or lending decision."
    )