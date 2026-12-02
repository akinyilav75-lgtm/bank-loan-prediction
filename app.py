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
    page_title="Credit Risk Review",
    page_icon="🏦",
    layout="wide"
)

# ------------------------------------------------------------
# Visual design: independent banking-inspired navy / blue / red
# ------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp { background: #F4F7FB; }
      [data-testid="stHeader"] { background: rgba(244,247,251,0.92); }
      .brandbar {
        background: #012169; color: white; padding: 10px 18px;
        border-radius: 10px; margin-bottom: 18px;
        display: flex; align-items: center; justify-content: space-between;
      }
      .brandname { font-size: 17px; font-weight: 750; letter-spacing: .2px; }
      .brandtag { color: #DCE8FA; font-size: 12px; }
      .hero {
        background: linear-gradient(105deg, rgba(1,33,105,.97), rgba(0,94,184,.88));
        padding: 26px 30px; border-radius: 14px; color: white;
        margin-bottom: 18px; border-bottom: 5px solid #E31837;
      }
      .hero h1 { color: white; margin: 0 0 8px 0; font-size: 2rem; }
      .hero p { color: #EAF2FF; margin: 0; font-size: 1rem; }
      div.stButton > button[kind="primary"] {
        background: #E31837; border-color: #E31837; color: white;
        border-radius: 8px; font-weight: 650;
      }
      div.stButton > button[kind="primary"]:hover {
        background: #B5122B; border-color: #B5122B; color: white;
      }
      [data-testid="stMetric"] {
        background: white; border: 1px solid #DCE4EF;
        padding: 16px; border-radius: 12px;
      }
      div[data-testid="stExpander"] {
        background: white; border: 1px solid #E1E8F0; border-radius: 10px;
      }
      .notice {
        background: #FFF4F5; border-left: 5px solid #E31837;
        color: #243247; padding: 12px 15px; border-radius: 7px;
      }
      section[data-testid="stSidebar"] { background: #EAF0F8; }
      @media (prefers-color-scheme: dark) {
        .stApp { background: #0E1726; }
        [data-testid="stMetric"] { background: #172438; }
        .notice { background: #2A2027; color: #F7E9EC; }
        section[data-testid="stSidebar"] { background: #111E31; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brandbar">
      <div class="brandname">CREDIT RISK REVIEW</div>
      <div class="brandtag">MODEL A&nbsp;&nbsp; | &nbsp;&nbsp;RISK ANALYTICS</div>
    </div>
    <div class="hero">
      <h1>Understand credit risk with data.</h1>
      <p>A machine-learning prototype for estimating next-month credit-card default risk.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Decorative editorial photograph from Unsplash; it does not affect predictions.
hero_image = (
    "https://images.unsplash.com/photo-1486406146926-c627a92ad1ab"
    "?auto=format&fit=crop&w=1800&q=85"
)
st.image(
    hero_image,
    caption="Modern financial-district architecture · Photo via Unsplash",
    use_container_width=True,
)

st.markdown(
    '<div class="notice"><b>Educational prototype:</b> This model estimates '
    'the probability of credit-card payment default next month. It is not a '
    'loan-approval system and must not be used to make real lending decisions.</div>',
    unsafe_allow_html=True,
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

st.markdown(
    """
    <hr>
    <div style="text-align:center; color:#64748B; font-size:12px; padding:10px 0;">
      Independent educational project · Inspired by a navy, blue and red banking palette
      · Not affiliated with Bank of America
    </div>
    """,
    unsafe_allow_html=True,
)
