
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Diabetes Risk Check",
    page_icon="🩺",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #E8A0A8;
    }

    .subtitle {
        font-size: 18px;
        color: #BBBBBB;
    }

    .metric-card {
        background-color: #292929;
        padding: 22px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #555555;
        min-height: 125px;
    }

    .metric-title {
        color: #BBBBBB;
        font-size: 16px;
    }

    .metric-value {
        color: #E8A0A8;
        font-size: 30px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_model():
    return joblib.load("logistic_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("diabetes-dataset.csv")


model = load_model()
df = load_data()

with open("metrics.json", "r") as file:
    metrics = json.load(file)


# ---------------- CUSTOM METRIC CARD ----------------

def metric_card(title, value):

    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
    """, unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🩺 Diabetes Risk Check")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Patient Prediction",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "An educational machine learning project "
    "using Logistic Regression."
)


# ==================================================
#                 DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Diabetes Risk Check</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning Prediction and Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write("")

    total_patients = len(df)

    non_diabetic = int((df["Outcome"] == 0).sum())

    diabetic = int((df["Outcome"] == 1).sum())

    # Metric cards

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card("Total Patients", total_patients)

    with col2:
        metric_card("Non-Diabetic", non_diabetic)

    with col3:
        metric_card("Diabetic", diabetic)

    st.write("")
    st.divider()

    # Diabetes distribution

    st.subheader("Diabetes Distribution")

    outcome_counts = df["Outcome"].value_counts().reset_index()

    outcome_counts.columns = ["Outcome", "Count"]

    outcome_counts["Outcome"] = outcome_counts["Outcome"].map({
        0: "Non-Diabetic",
        1: "Diabetic"
    })

    fig = px.pie(
        outcome_counts,
        names="Outcome",
        values="Count",
        title="Patient Outcome Distribution",
        color="Outcome",
        color_discrete_map={
            "Non-Diabetic": "#82C7F5",
            "Diabetic": "#E87979"
        },
        hole=0.35
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Glucose distribution

    st.subheader("Glucose Level Analysis")

    fig2 = px.histogram(
        df,
        x="Glucose",
        color="Outcome",
        nbins=30,
        title="Glucose Distribution by Diabetes Outcome",
        color_discrete_map={
            0: "#82C7F5",
            1: "#E87979"
        },
        labels={
            "Glucose": "Glucose Level",
            "Outcome": "Diabetes Outcome"
        }
    )

    st.plotly_chart(fig2, use_container_width=True)

    # BMI analysis

    st.subheader("BMI Analysis")

    fig3 = px.box(
        df,
        x="Outcome",
        y="BMI",
        color="Outcome",
        title="BMI Comparison",
        color_discrete_map={
            0: "#82C7F5",
            1: "#E87979"
        },
        labels={
            "Outcome": "Diabetes Outcome",
            "BMI": "Body Mass Index"
        }
    )

    st.plotly_chart(fig3, use_container_width=True)


# ==================================================
#              PATIENT PREDICTION PAGE
# ==================================================

elif page == "Patient Prediction":

    st.title("Patient Diabetes Prediction")

    st.write(
        "Enter the patient details to get a machine learning prediction."
    )

    st.divider()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            pregnancies = st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                value=1
            )

            glucose = st.number_input(
                "Glucose",
                min_value=1,
                max_value=300,
                value=120
            )

            bp = st.number_input(
                "Blood Pressure",
                min_value=1,
                max_value=200,
                value=70
            )

            skin = st.number_input(
                "Skin Thickness",
                min_value=1,
                max_value=100,
                value=25
            )

        with col2:

            insulin = st.number_input(
                "Insulin",
                min_value=1,
                max_value=900,
                value=80
            )

            bmi = st.number_input(
                "BMI",
                min_value=1.0,
                max_value=80.0,
                value=28.5
            )

            dpf = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=3.0,
                value=0.5
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30
            )

        submitted = st.form_submit_button(
            "Predict Diabetes",
            use_container_width=True
        )

    if submitted:

        patient_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }])

        prediction = model.predict(patient_data)[0]

        probability = model.predict_proba(patient_data)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            metric_card(
                "Predicted Class",
                int(prediction)
            )

        with col2:
            metric_card(
                "Class 1 Probability",
                f"{probability * 100:.2f}%"
            )

        if prediction == 1:

            st.warning(
                "Model Prediction: Diabetic (Class 1)"
            )

        else:

            st.success(
                "Model Prediction: Non-Diabetic (Class 0)"
            )

        st.progress(float(probability))

        st.caption(
            "This is an educational machine learning prediction, "
            "not a medical diagnosis or clinically validated risk assessment."
        )


# ==================================================
#              MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results of the Logistic Regression model."
    )

    st.divider()

    # First row

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Accuracy",
            f"{metrics['Accuracy'] * 100:.2f}%"
        )

    with col2:
        metric_card(
            "Precision",
            f"{metrics['Precision'] * 100:.2f}%"
        )

    with col3:
        metric_card(
            "Recall",
            f"{metrics['Recall'] * 100:.2f}%"
        )

    st.write("")

    # Second row

    col4, col5 = st.columns(2)

    with col4:
        metric_card(
            "F1 Score",
            f"{metrics['F1 Score'] * 100:.2f}%"
        )

    with col5:
        metric_card(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.3f}"
        )

    st.divider()

    st.subheader("Evaluation Metrics Explanation")

    st.write("""
    - **Accuracy:** Overall percentage of correct predictions.
    - **Precision:** How many predicted positive cases were actually positive.
    - **Recall:** How many actual positive cases were correctly identified.
    - **F1 Score:** Balance between precision and recall.
    - **ROC-AUC:** Measures how well the model distinguishes between the two classes.
    """)

    st.info(
        "Algorithm Used: Logistic Regression | "
        "Learning Type: Supervised Learning | "
        "Problem Type: Binary Classification"
    )
