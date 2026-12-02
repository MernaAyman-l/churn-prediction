import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/best_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def build_input_row(tenure, monthly, contract, internet, payment, tech, security):
    row = {
        "SeniorCitizen": 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
        "gender_Male": 1,
        "Partner_Yes": 0,
        "Dependents_Yes": 0,
        "PhoneService_Yes": 1,
        "MultipleLines_No phone service": 0,
        "MultipleLines_Yes": 0,
        "InternetService_Fiber optic": 0,
        "InternetService_No": 0,
        "OnlineSecurity_No internet service": 0,
        "OnlineSecurity_Yes": 0,
        "OnlineBackup_No internet service": 0,
        "OnlineBackup_Yes": 0,
        "DeviceProtection_No internet service": 0,
        "DeviceProtection_Yes": 0,
        "TechSupport_No internet service": 0,
        "TechSupport_Yes": 0,
        "StreamingTV_No internet service": 0,
        "StreamingTV_Yes": 0,
        "StreamingMovies_No internet service": 0,
        "StreamingMovies_Yes": 0,
        "Contract_One year": 0,
        "Contract_Two year": 0,
        "PaperlessBilling_Yes": 1,
        "PaymentMethod_Credit card (automatic)": 0,
        "PaymentMethod_Electronic check": 0,
        "PaymentMethod_Mailed check": 0,
    }

    if internet == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif internet == "No":
        row["InternetService_No"] = 1
    if security == "Yes":
        row["OnlineSecurity_Yes"] = 1
    elif security == "No internet service":
        row["OnlineSecurity_No internet service"] = 1
    if tech == "Yes":
        row["TechSupport_Yes"] = 1
    elif tech == "No internet service":
        row["TechSupport_No internet service"] = 1
    if contract == "One year":
        row["Contract_One year"] = 1
    elif contract == "Two year":
        row["Contract_Two year"] = 1
    if payment in ["Credit card (automatic)", "Electronic check", "Mailed check"]:
        row[f"PaymentMethod_{payment}"] = 1

    return pd.DataFrame([row])


st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

st.markdown(
    """
    <div style="text-align:center; padding: 0.5rem 0 1.5rem 0;">
        <h1 style="margin-bottom:0.2rem;">📉 Customer Churn Prediction</h1>
        <p style="opacity:0.75; font-size:1.05rem;">
            ادخلي بيانات العميل وهنحسب احتمال إنه يسيب الشركة
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.subheader("بيانات العميل")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        tenure = st.slider("مدة التعاقد (شهور)", 0, 72, 12)
        monthly = st.number_input("الفاتورة الشهرية ($)", 0.0, 200.0, 70.0, step=1.0)
        contract = st.selectbox("نوع العقد", ["Month-to-month", "One year", "Two year"])
    with col2:
        internet = st.selectbox("نوع الإنترنت", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox(
            "طريقة الدفع",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

    calculate = st.button("احسبي احتمال الـChurn", type="primary", use_container_width=True)

if calculate:
    X_input = build_input_row(tenure, monthly, contract, internet, payment, tech, security)
    model = load_model()
    proba = float(model.predict_proba(X_input)[0, 1])

    st.write("")
    with st.container(border=True):
        st.markdown("#### نتيجة التوقع")
        st.metric("احتمال الـChurn", f"{proba:.1%}")
        st.progress(proba)
        if proba >= 0.5:
            st.error("العميل ده معرّض للمغادرة. يستاهل عرض تحويل لعقد طويل.")
        else:
            st.success("احتمال مغادرة العميل ده منخفض.")