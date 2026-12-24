from pathlib import Path
import subprocess
import sys
import streamlit as st
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")
st.title("Customer Churn Prediction & Retention Analytics")
st.caption("Educational portfolio project using the public IBM Telco Customer Churn sample dataset.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.info("Model not found. Training it now on the public sample dataset...")
        subprocess.run([sys.executable, str(ROOT / "train_model.py")], check=True)
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        subprocess.run([sys.executable, str(ROOT / "download_data.py")], check=True)
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
    model = load_model()
except Exception as exc:
    st.error(f"Could not prepare the project data/model: {exc}")
    st.stop()

total = len(df)
churned = int((df["Churn"].astype(str).str.lower() == "yes").sum())
c1, c2, c3 = st.columns(3)
c1.metric("Customers", f"{total:,}")
c2.metric("Churned customers", f"{churned:,}")
c3.metric("Observed churn rate", f"{churned / total:.1%}")

st.subheader("Explore churn patterns")
left, right = st.columns(2)
with left:
    st.write("**Churn by contract type**")
    contract = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    st.bar_chart(contract)
with right:
    st.write("**Customer tenure distribution**")
    st.bar_chart(df.groupby("Churn")["tenure"].mean())

st.divider()
st.subheader("Estimate churn risk for a customer")
st.write("Enter a sample customer profile. The model returns an estimated churn probability.")
with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has partner", ["Yes", "No"])
        dependents = st.selectbox("Has dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
    with col2:
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No phone service", "No", "Yes"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
    with col3:
        protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        contract_type = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0)
    total_charges = st.number_input("Total charges ($)", min_value=0.0, max_value=10000.0, value=float(monthly * tenure))
    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    sample = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": tech, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract_type, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total_charges
    }])
    probability = float(model.predict_proba(sample)[0, 1])
    st.metric("Estimated churn probability", f"{probability:.1%}")
    if probability >= 0.60:
        st.warning("High estimated risk. Consider a proactive retention conversation.")
    elif probability >= 0.35:
        st.info("Moderate estimated risk. Monitor engagement and service experience.")
    else:
        st.success("Lower estimated risk based on the entered profile.")
    st.caption("This is a model estimate for learning purposes, not a guarantee or a production decision.")

st.divider()
st.caption("Dataset: IBM Telco Customer Churn sample. Do not use this demo to make consequential decisions about real customers.")
