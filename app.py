from pathlib import Path
import subprocess
import sys

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: radial-gradient(circle at 80% 0%, #21103e 0%, #0b0b12 42%, #08090f 100%); color: #f4f0ff; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #0b0714; border-right: 1px solid #302044; }
[data-testid="stMetric"] { background: linear-gradient(135deg,#171022,#100d1a); border: 1px solid #392353; padding: 16px 18px; border-radius: 14px; }
[data-testid="stMetricLabel"] { color: #b9a9d5 !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 800; }
h1, h2, h3 { color: #ffffff !important; }
div[data-testid="stPlotlyChart"] { background: #0d0b13; border: 1px solid #302044; border-radius: 14px; padding: 8px; }
.hero { padding: 8px 0 18px 0; }
.hero small { color: #b98cff; letter-spacing: 2px; font-weight: 700; }
.hero h1 { margin: 4px 0 0 0; font-size: 2.2rem; }
.hero p { color: #b8a9ce; margin-top: 4px; }
section[data-testid="stSidebar"] .stButton button { background: #6e2dbd; color: white; border: 0; }
hr { border-color: #302044; }
</style>
""", unsafe_allow_html=True)

PURPLE = "#a855f7"
PINK = "#d879e8"
BLUE = "#6257e8"
MUTED = "#b7a9ca"
PLOT_BG = "#0d0b13"

def chart_layout(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#eee7fa", family="Inter"),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        xaxis=dict(gridcolor="#30283a", zerolinecolor="#30283a"),
        yaxis=dict(gridcolor="#30283a", zerolinecolor="#30283a"),
    )
    return fig

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        subprocess.run([sys.executable, str(ROOT / "download_data.py")], check=True)
    data = pd.read_csv(DATA_PATH)
    data["Churn"] = data["Churn"].astype(str).str.strip().str.title()
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce")
    data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    return data

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.info("First run: training the churn prediction model...")
        subprocess.run([sys.executable, str(ROOT / "train_model.py")], check=True)
    return joblib.load(MODEL_PATH)

try:
    df_all = load_data()
    model = load_model()
except Exception as exc:
    st.error(f"Could not load project data/model: {exc}")
    st.stop()

# ---------- Sidebar filters ----------
st.sidebar.markdown("## 📡 CHURN ANALYTICS")
st.sidebar.caption("Telecommunication customer insights")
contracts = sorted(df_all["Contract"].dropna().unique().tolist())
internet_types = sorted(df_all["InternetService"].dropna().unique().tolist())
selected_contracts = st.sidebar.multiselect("Contract type", contracts, default=contracts)
selected_internet = st.sidebar.multiselect("Internet service", internet_types, default=internet_types)
selected_churn = st.sidebar.multiselect("Customer status", ["Yes", "No"], default=["Yes", "No"])
st.sidebar.markdown("---")
st.sidebar.caption("Filters update the dashboard charts and KPIs.")

df = df_all[
    df_all["Contract"].isin(selected_contracts)
    & df_all["InternetService"].isin(selected_internet)
    & df_all["Churn"].isin(selected_churn)
].copy()

if df.empty:
    st.warning("No customers match these filters. Change the filters in the sidebar.")
    st.stop()

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <small>◉ TELECOMMUNICATION CUSTOMER INTELLIGENCE</small>
  <h1>Customer Churn Overview Dashboard</h1>
  <p>Understand churn patterns, customer segments and retention opportunities at a glance.</p>
</div>
""", unsafe_allow_html=True)

total = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = total - churned
churn_rate = churned / total if total else 0
retention_rate = retained / total if total else 0
avg_monthly = df["MonthlyCharges"].mean()
avg_tenure = df["tenure"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("CUSTOMERS", f"{total:,}")
k2.metric("CHURNED", f"{churned:,}", f"{churn_rate:.1%} churn rate")
k3.metric("RETAINED", f"{retained:,}", f"{retention_rate:.1%} retention")
k4.metric("AVG. MONTHLY CHARGES", f"${avg_monthly:,.2f}")
k5.metric("AVG. TENURE", f"{avg_tenure:.1f} months")

st.markdown("---")

# ---------- Main charts ----------
left, middle, right = st.columns([1.35, 1.15, 1])
with left:
    st.subheader("Churn by Contract")
    contract_counts = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
    fig = px.bar(contract_counts, x="Contract", y="Customers", color="Churn",
                 barmode="group", color_discrete_map={"No": BLUE, "Yes": PURPLE},
                 category_orders={"Churn": ["No", "Yes"]})
    st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

with middle:
    st.subheader("Churn by Internet Service")
    internet_counts = df.groupby(["InternetService", "Churn"]).size().reset_index(name="Customers")
    fig = px.bar(internet_counts, x="InternetService", y="Customers", color="Churn",
                 barmode="group", color_discrete_map={"No": BLUE, "Yes": PINK})
    st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

with right:
    st.subheader("Retention vs Churn")
    pie = pd.DataFrame({"Status": ["Retained", "Churned"], "Customers": [retained, churned]})
    fig = px.pie(pie, names="Status", values="Customers", hole=0.68,
                 color="Status", color_discrete_map={"Retained": PURPLE, "Churned": BLUE})
    fig.update_traces(textinfo="percent", textfont=dict(color="white", size=12))
    st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

# ---------- Segment charts ----------
a, b, c = st.columns(3)
with a:
    st.subheader("Churn by Payment Method")
    pay = df.groupby(["PaymentMethod", "Churn"]).size().reset_index(name="Customers")
    fig = px.bar(pay, x="PaymentMethod", y="Customers", color="Churn",
                 barmode="group", color_discrete_map={"No": BLUE, "Yes": PURPLE})
    fig.update_xaxes(tickangle=-25)
    st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

with b:
    st.subheader("Churn by Gender")
    gender = df.groupby(["gender", "Churn"]).size().reset_index(name="Customers")
    fig = px.bar(gender, x="gender", y="Customers", color="Churn",
                 barmode="group", color_discrete_map={"No": BLUE, "Yes": PINK})
    st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

with c:
    st.subheader("Churn by Tenure")
    tenure = df.copy()
    tenure["Tenure Group"] = pd.cut(
        tenure["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0–12", "13–24", "25–48", "49–72"]
    )
    ten = tenure.groupby(["Tenure Group", "Churn"], observed=False).size().reset_index(name="Customers")
    fig = px.bar(ten, x="Tenure Group", y="Customers", color="Churn",
                 barmode="group", color_discrete_map={"No": BLUE, "Yes": PURPLE})
    st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

# ---------- Monthly charges / customer table ----------
st.markdown("---")
l, r = st.columns([1, 1.4])
with l:
    st.subheader("Monthly Charges Distribution")
    fig = px.histogram(df, x="MonthlyCharges", color="Churn", nbins=24,
                       barmode="overlay", opacity=0.78,
                       color_discrete_map={"No": BLUE, "Yes": PURPLE})
    st.plotly_chart(chart_layout(fig, 320), use_container_width=True)
with r:
    st.subheader("Customer Segment Summary")
    summary = df.groupby("Contract").agg(
        Customers=("Churn", "size"),
        Churned=("Churn", lambda s: int((s == "Yes").sum())),
        Avg_Monthly_Charges=("MonthlyCharges", "mean"),
        Avg_Tenure=("tenure", "mean"),
    ).reset_index()
    summary["Churn Rate"] = (summary["Churned"] / summary["Customers"] * 100).round(1).astype(str) + "%"
    summary["Avg Monthly Charges"] = summary["Avg_Monthly_Charges"].map(lambda x: f"${x:,.2f}")
    summary["Avg Tenure"] = summary["Avg_Tenure"].map(lambda x: f"{x:.1f} months")
    st.dataframe(summary[["Contract", "Customers", "Churned", "Churn Rate", "Avg Monthly Charges", "Avg Tenure"]],
                 use_container_width=True, hide_index=True)

# ---------- Prediction ----------
st.markdown("---")
st.header("🎯 Individual Customer Churn Prediction")
st.caption("Enter a customer profile to estimate churn probability using the project's trained Logistic Regression pipeline.")

with st.expander("Open prediction form", expanded=False):
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has partner", ["Yes", "No"])
            dependents = st.selectbox("Has dependents", ["Yes", "No"])
            tenure_value = st.slider("Tenure (months)", 0, 72, 12)
        with col2:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No phone service", "No", "Yes"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        with col3:
            tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            contract_type = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
        monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0)
        total_charges = st.number_input("Total charges ($)", min_value=0.0, max_value=10000.0,
                                        value=float(monthly * tenure_value))
        submitted = st.form_submit_button("Predict churn probability", use_container_width=True)

    if submitted:
        sample = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure_value, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": tech, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract_type, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total_charges
        }])
        probability = float(model.predict_proba(sample)[0, 1])
        p1, p2 = st.columns([1, 2])
        p1.metric("Estimated churn probability", f"{probability:.1%}")
        if probability >= 0.60:
            p2.error("High estimated risk — consider a proactive retention conversation.")
        elif probability >= 0.35:
            p2.warning("Moderate estimated risk — monitor engagement and service experience.")
        else:
            p2.success("Lower estimated risk based on the entered profile.")

st.markdown("---")
st.caption("Dataset: IBM Telco Customer Churn sample. This is an educational demonstration; predictions are estimates and should not be the sole basis for real customer decisions.")
