import streamlit as st
import pandas as pd
import pickle
import base64

# ----------------------------
# Load Model & Scaler
# ----------------------------
@st.cache_resource
def load_artifacts():
    with open("rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Loan Default Risk Analyzer",
    page_icon="💼",
    layout="wide",
)

# ----------------------------
# Custom CSS for professional look
# ----------------------------
st.markdown("""
<style>
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background-color: #f8f9fb;
    }
    .main-title {
        font-size: 40px;
        font-weight: 700;
        color: #1a1a1a;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-title {
        font-size: 18px;
        color: #666;
        text-align: center;
        margin-bottom: 40px;
    }
    .stButton button {
        width: 100%;
        background: linear-gradient(90deg, #0072ff, #00c6ff);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        height: 3em;
        border: none;
    }
    .stButton button:hover {
        background: linear-gradient(90deg, #0052cc, #0099cc);
        color: #fff;
    }
    .prediction-card {
        background: white;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        text-align: center;
    }
    .result-success {
        color: #28a745;
        font-size: 24px;
        font-weight: bold;
    }
    .result-danger {
        color: #dc3545;
        font-size: 24px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Header
# ----------------------------
st.markdown('<div class="main-title">💼 Loan Default Risk Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">An AI-powered tool to evaluate applicant loan default probability</div>', unsafe_allow_html=True)

st.markdown("---")

# ----------------------------
# Two-column Layout
# ----------------------------
col1, col2 = st.columns([1,1])

with col1:
    st.header("📌 Applicant Information")
    income = st.number_input("Annual Income (USD)", min_value=1000, max_value=500000, value=50000, step=1000)
    credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=650)
    loan_amount = st.number_input("Loan Amount", min_value=500, max_value=100000, value=15000, step=500)
    dti_ratio = st.slider("Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01)
    employment_years = st.slider("Employment Years", min_value=0, max_value=50, value=5, step=1)
    age = st.slider("Age", min_value=18, max_value=100, value=35, step=1)

    input_df = pd.DataFrame([{
        "income": income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "dti_ratio": dti_ratio,
        "employment_years": employment_years,
        "age": age
    }])

    st.markdown("### Applicant Data Preview")
    st.dataframe(input_df, use_container_width=True)

with col2:
    st.header("🔮 Prediction Result")

    if st.button("Run Prediction"):
        # Scale and predict
        X_scaled = scaler.transform(input_df)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0, 1]

        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)

        if pred == 1:
            st.markdown('<div class="result-danger">🚨 Likely to DEFAULT</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-success">✅ Not Likely to Default</div>', unsafe_allow_html=True)

        st.write(f"**Probability of Default:** {prob:.2%}")
        st.progress(int(prob * 100))

        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("📊 Detailed Insights"):
            st.write("""
            - **Default = 1** → Applicant has high risk of not repaying loan.
            - **Default = 0** → Applicant is considered safe.
            - Default probability gives the model’s confidence.
            - Adjust decision threshold according to your risk tolerance.
            """)

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.markdown("© 2025 Fintech AI Solutions | Powered by Streamlit + Random Forest", unsafe_allow_html=True)
