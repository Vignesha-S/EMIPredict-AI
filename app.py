# ======================================================
# EMIPredict AI - Intelligent Financial Risk Assessment Platform
# ======================================================

import streamlit as st
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
from xgboost import XGBClassifier, XGBRegressor
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------
# Page setup
# --------------------------
st.set_page_config(page_title="EMIPredict AI", layout="wide")
st.title("💰 EMIPredict AI - Intelligent Financial Risk Assessment")
st.markdown("#### Predict EMI Eligibility and Maximum EMI Capacity Instantly")

# --------------------------
# Load models and feature structure
# --------------------------
CLASS_MODEL_NAME = "EMIPredict_XGBoost_Classifier"
REG_MODEL_NAME   = "EMIPredict_XGBoost_Regressor"

@st.cache_resource
def load_assets():
    clf_uri = f"models:/{CLASS_MODEL_NAME}/latest"
    reg_uri = f"models:/{REG_MODEL_NAME}/latest"
    clf_model = mlflow.sklearn.load_model(clf_uri)
    reg_model = mlflow.sklearn.load_model(reg_uri)
    feature_columns = joblib.load("feature_columns.pkl")
    return clf_model, reg_model, feature_columns

clf_model, reg_model, feature_columns = load_assets()

# --------------------------
# Sidebar Navigation
# --------------------------
page = st.sidebar.radio("Navigation", ["Prediction", "Data Explorer", "About"])

# ======================================================
# Prediction Page
# ======================================================
if page == "Prediction":
    st.subheader("📊 EMI Prediction Dashboard")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 18, 70, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married"])
        education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])
    with col2:
        monthly_salary = st.number_input("Monthly Salary (INR)", 10000, 200000, 50000)
        years_of_employment = st.slider("Years of Employment", 0.5, 35.0, 5.0)
        employment_type = st.selectbox("Employment Type", ["Private", "Government", "Self-Employed"])
        company_type = st.selectbox("Company Type", ["Startup", "Small", "Mid-size", "MNC", "Large Indian"])
    with col3:
        family_size = st.number_input("Family Size", 1, 10, 3)
        dependents = st.number_input("Dependents", 0, 5, 1)
        existing_loans = st.selectbox("Existing Loans", ["Yes", "No"])
        credit_score = st.slider("Credit Score", 300, 850, 700)

    st.markdown("---")
    col4, col5, col6 = st.columns(3)
    with col4:
        requested_amount = st.number_input("Requested Loan Amount (INR)", 10000, 1500000, 250000)
    with col5:
        requested_tenure = st.number_input("Requested Tenure (Months)", 3, 84, 24)
    with col6:
        emi_scenario = st.selectbox("EMI Scenario", [
            "E-commerce Shopping EMI",
            "Home Appliances EMI",
            "Vehicle EMI",
            "Personal Loan EMI",
            "Education EMI"
        ])

    if st.button("Predict EMI Eligibility & Amount", use_container_width=True):
        # --------------------------
        # Create input dataframe
        # --------------------------
        sample = pd.DataFrame({
            "age": [age],
            "gender": [gender],
            "marital_status": [marital_status],
            "education": [education],
            "monthly_salary": [monthly_salary],
            "employment_type": [employment_type],
            "years_of_employment": [years_of_employment],
            "company_type": [company_type],
            "family_size": [family_size],
            "dependents": [dependents],
            "existing_loans": [existing_loans],
            "credit_score": [credit_score],
            "requested_amount": [requested_amount],
            "requested_tenure": [requested_tenure],
            "emi_scenario": [emi_scenario],
        })

        # --------------------------
        # Encode categorical features (same mappings as training)
        # --------------------------
        cat_map = {
            "gender": {"Male": 1, "Female": 0},
            "marital_status": {"Married": 1, "Single": 0},
            "employment_type": {"Private": 0, "Government": 1, "Self-Employed": 2},
            "existing_loans": {"Yes": 1, "No": 0},
            "emi_scenario": {
                "E-commerce Shopping EMI": 0,
                "Home Appliances EMI": 1,
                "Vehicle EMI": 2,
                "Personal Loan EMI": 3,
                "Education EMI": 4,
            },
            "education": {
                "High School": 0,
                "Graduate": 1,
                "Post Graduate": 2,
                "Professional": 3,
            },
            "company_type": {
                "Startup": 0,
                "Small": 1,
                "Mid-size": 2,
                "MNC": 3,
                "Large Indian": 4,
            },
        }

        for col, mapping in cat_map.items():
            if col in sample.columns:
                sample[col] = sample[col].map(mapping)

        # --------------------------
        # Create engineered features dynamically
        # --------------------------
        sample["total_expenses"] = (
            sample["monthly_salary"] * 0.6  # assumption: 60% avg expenses if not explicitly entered
        )
        sample["debt_to_income_ratio"] = (
            sample["requested_amount"] / (sample["monthly_salary"] * sample["requested_tenure"])
        )
        sample["expense_to_income_ratio"] = sample["total_expenses"] / sample["monthly_salary"]
        sample["affordability_ratio"] = (sample["monthly_salary"] - sample["total_expenses"]) / (sample["requested_amount"] / sample["requested_tenure"])
        sample["savings_potential"] = sample["monthly_salary"] - sample["total_expenses"]
        sample["credit_income_interaction"] = sample["credit_score"] * sample["monthly_salary"]
        sample["loan_tenure_interaction"] = sample["requested_amount"] * sample["requested_tenure"]

        # --------------------------
        # Align to model's expected feature set
        # --------------------------
        sample = sample.apply(pd.to_numeric, errors="ignore")
        X_filled = pd.DataFrame(0, index=[0], columns=feature_columns)
        for col in sample.columns:
            if col in X_filled.columns:
                X_filled[col] = sample[col].values

        # --------------------------
        # Predictions
        # --------------------------
        pred_class = clf_model.predict(X_filled)[0]
        pred_emi = reg_model.predict(X_filled)[0]

        # --------------------------
        # Display Results
        # --------------------------
        if pred_class == "Eligible":
            st.success(f"✅ **EMI Eligibility:** {pred_class}")
        elif pred_class == "High_Risk":
            st.warning(f"⚠️ **EMI Eligibility:** {pred_class}")
        else:
            st.error(f"❌ **EMI Eligibility:** {pred_class}")

        st.info(f"💸 **Predicted Maximum EMI:** ₹ {pred_emi:,.2f}")

        # Add interpretation section
        st.markdown("#### 🔍 Interpretation")
        if pred_class == "Eligible":
            st.write("This customer demonstrates strong repayment capacity. The EMI amount predicted is safe under normal financial conditions.")
        elif pred_class == "High_Risk":
            st.write("This profile has elevated financial stress indicators. Recommend re-evaluation or shorter tenure to reduce risk.")
        else:
            st.write("The financial indicators suggest high risk of default. EMI approval is not recommended without collateral or higher credit score.")

# ======================================================
# Data Explorer Page
# ======================================================
elif page == "Data Explorer":
    st.subheader("📈 Data Explorer & Visual Insights")
    uploaded = st.file_uploader("Upload financial dataset (CSV)", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head())
        st.write("### Quick Statistics")
        st.write(df.describe())
        if st.checkbox("Show correlation heatmap"):
            fig, ax = plt.subplots(figsize=(10,6))
            sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
            st.pyplot(fig)

# ======================================================
# About Page
# ======================================================
else:
    st.subheader("ℹ️ About EMIPredict AI")
    st.markdown("""
    **Project:** EMIPredict AI – Intelligent Financial Risk Assessment Platform  
    **Domain:** FinTech and Banking  
    **Backend Models:**  
    - XGBoost Classifier → EMI Eligibility Prediction  
    - XGBoost Regressor → Maximum EMI Amount Prediction  

    **Key Features:**  
    - Dual prediction engine (classification + regression)  
    - Real-time data-driven EMI evaluation  
    - Integrated MLflow tracking and model versioning  
    - Designed for deployment on Streamlit Cloud  

    ---
    Built by **VIGNESHA S**
    """)
