import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide"
)

# ── Load Artifacts ────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("model/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("model/scale_cols.pkl", "rb") as f:
        scale_cols = pickle.load(f)
    return model, scaler, feature_columns, scale_cols

model, scaler, feature_columns, scale_cols = load_artifacts()

# ── UI ────────────────────────────────────────────────────
st.title("👥 HR Employee Attrition Predictor")
st.markdown("Fill in employee details to predict whether they are at risk of leaving the company.")
st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Info")
    age              = st.slider("Age", 18, 60, 35)
    gender           = st.selectbox("Gender", ["Male", "Female"])
    marital_status   = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    distance         = st.number_input("Distance from Home (km)", 1, 30, 10)
    education        = st.selectbox("Education Level", [1, 2, 3, 4, 5],
                                    format_func=lambda x: {1:"Below College",2:"College",
                                                           3:"Bachelor",4:"Master",5:"Doctor"}[x])
    education_field  = st.selectbox("Education Field", ["Life Sciences","Medical","Marketing",
                                                         "Technical Degree","Human Resources","Other"])

with col2:
    st.subheader("💼 Job Details")
    department       = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    job_role         = st.selectbox("Job Role", ["Sales Executive","Research Scientist",
                                                  "Laboratory Technician","Manufacturing Director",
                                                  "Healthcare Representative","Manager",
                                                  "Research Director","Human Resources",
                                                  "Sales Representative"])
    job_level        = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    job_involvement  = st.slider("Job Involvement (1-4)", 1, 4, 3)
    business_travel  = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    overtime         = st.selectbox("Works Overtime?", ["Yes", "No"])

with col3:
    st.subheader("📊 Compensation & Experience")
    monthly_income       = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
    daily_rate           = st.number_input("Daily Rate", 100, 1500, 800)
    hourly_rate          = st.number_input("Hourly Rate", 30, 100, 65)
    monthly_rate         = st.number_input("Monthly Rate", 2000, 27000, 14000, step=500)
    percent_hike         = st.slider("Percent Salary Hike", 11, 25, 14)
    stock_option         = st.selectbox("Stock Option Level", [0, 1, 2, 3])
    total_working_years  = st.slider("Total Working Years", 0, 40, 10)
    years_at_company     = st.slider("Years at Company", 0, 40, 5)

st.divider()
col4, col5 = st.columns(2)

with col4:
    st.subheader("🏢 Workplace")
    env_satisfaction     = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    rel_satisfaction     = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
    work_life_balance    = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
    performance_rating   = st.selectbox("Performance Rating", [3, 4])
    num_companies        = st.slider("Companies Worked At", 0, 9, 2)
    training_times       = st.slider("Training Times Last Year", 0, 6, 2)

with col5:
    st.subheader("📅 Tenure Details")
    years_in_role        = st.slider("Years in Current Role", 0, 18, 3)
    years_since_promo    = st.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_manager   = st.slider("Years With Current Manager", 0, 17, 3)
    paperless_billing    = st.selectbox("Paperless Billing", ["Yes", "No"])  # kept for completeness

st.divider()

if st.button("🔍 Predict Attrition Risk", use_container_width=True, type="primary"):

    # ── Build raw dict ────────────────────────────────────
    raw = {
        "Age":                      age,
        "DailyRate":                daily_rate,
        "DistanceFromHome":         distance,
        "Education":                education,
        "EnvironmentSatisfaction":  env_satisfaction,
        "Gender":                   1 if gender == "Male" else 0,
        "HourlyRate":               hourly_rate,
        "JobInvolvement":           job_involvement,
        "JobLevel":                 job_level,
        "JobSatisfaction":          job_satisfaction,
        "MonthlyIncome":            monthly_income,
        "MonthlyRate":              monthly_rate,
        "NumCompaniesWorked":       num_companies,
        "OverTime":                 1 if overtime == "Yes" else 0,
        "PercentSalaryHike":        percent_hike,
        "PerformanceRating":        performance_rating,
        "RelationshipSatisfaction": rel_satisfaction,
        "StockOptionLevel":         stock_option,
        "TotalWorkingYears":        total_working_years,
        "TrainingTimesLastYear":    training_times,
        "WorkLifeBalance":          work_life_balance,
        "YearsAtCompany":           years_at_company,
        "YearsInCurrentRole":       years_in_role,
        "YearsSinceLastPromotion":  years_since_promo,
        "YearsWithCurrManager":     years_with_manager,
    }

    # Zero-fill all feature columns
    input_dict = {col: 0 for col in feature_columns}
    for k, v in raw.items():
        if k in input_dict:
            input_dict[k] = v

    # One-hot encoded fields
    ohe_map = {
        "BusinessTravel": business_travel,
        "Department":     department,
        "EducationField": education_field,
        "JobRole":        job_role,
        "MaritalStatus":  marital_status,
    }
    for field, value in ohe_map.items():
        col_name = f"{field}_{value}"
        if col_name in input_dict:
            input_dict[col_name] = 1

    input_df = pd.DataFrame([input_dict])[feature_columns]

    # Scale numeric columns
    scale_present = [c for c in scale_cols if c in input_df.columns]
    input_df[scale_present] = scaler.transform(input_df[scale_present])

    # Predict
    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # ── Results ───────────────────────────────────────────
    st.markdown("## 📊 Prediction Result")
    rcol1, rcol2 = st.columns(2)

    with rcol1:
        if prediction == 1:
            st.error(f"## ⚠️ High Attrition Risk")
            st.markdown(f"**This employee is likely to leave.** ({probability*100:.1f}% probability)")
        else:
            st.success(f"## ✅ Low Attrition Risk")
            st.markdown(f"**This employee is likely to stay.** ({(1-probability)*100:.1f}% confidence)")

        st.progress(float(probability), text=f"Attrition Probability: {probability*100:.1f}%")

    with rcol2:
        st.markdown("### 🔑 Risk Factors in This Profile")
        risks = []
        if overtime == "Yes":           risks.append("⚠️ Works overtime")
        if job_satisfaction <= 2:       risks.append("⚠️ Low job satisfaction")
        if work_life_balance <= 2:      risks.append("⚠️ Poor work-life balance")
        if monthly_income < 3000:       risks.append("⚠️ Low monthly income")
        if marital_status == "Single":  risks.append("⚠️ Single (higher mobility)")
        if years_at_company < 3:        risks.append("⚠️ Short tenure (<3 years)")
        if distance > 15:               risks.append("⚠️ Long commute")
        if business_travel == "Travel_Frequently": risks.append("⚠️ Frequent business travel")

        if risks:
            for r in risks:
                st.markdown(r)
        else:
            st.markdown("✅ No major risk factors detected")

st.markdown("---")
st.caption("Model: Random Forest (Tuned) | Dataset: IBM HR Analytics | Balanced with SMOTE")
