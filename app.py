import streamlit as st
import pandas as pd
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Mental Health Score Predictor",
    page_icon="🧠",
    layout="wide"
)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load("Mental_Health_Model.pkl")


model = load_model()


# =========================================================
# HEADER
# =========================================================

st.title("🧠 Mental Health Score Predictor")

st.write(
    "Predict an estimated mental health score using "
    "academic, lifestyle, and social-media related factors."
)

st.divider()


# =========================================================
# PERSONAL & ACADEMIC INFORMATION
# =========================================================

st.header("👤 Personal & Academic Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=21,
        step=1
    )

with col2:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

with col3:
    country = st.selectbox(
        "Country",
        [
            "India",
            "USA",
            "Canada",
            "Australia",
            "Other"
        ]
    )


col1, col2 = st.columns(2)

with col1:
    academic_level = st.selectbox(
        "Academic Level",
        [
            "High School",
            "Undergraduate",
            "Graduate"
        ]
    )

with col2:
    stress_level = st.selectbox(
        "Stress Level",
        [
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )


st.divider()


# =========================================================
# SOCIAL MEDIA INFORMATION
# =========================================================

st.header("📱 Social Media Usage")

col1, col2, col3 = st.columns(3)

with col1:
    avg_daily_usage = st.number_input(
        "Average Daily Usage (hours)",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.1
    )

with col2:
    daily_unlocks = st.number_input(
        "Daily Phone Unlocks",
        min_value=0,
        max_value=1000,
        value=100,
        step=1
    )

with col3:
    most_used_platform = st.selectbox(
        "Most Used Platform",
        [
            "Facebook",
            "Instagram",
            "Snapchat",
            "LinkedIn",
            "Twitter",
            "TikTok",
            "YouTube",
            "Other"
        ]
    )


purpose_of_use = st.selectbox(
    "Purpose of Social Media Use",
    [
        "Entertainment",
        "Education",
        "Networking",
        "Communication",
        "Other"
    ]
)


st.divider()


# =========================================================
# LIFESTYLE INFORMATION
# =========================================================

st.header("🌱 Lifestyle & Well-being")

col1, col2, col3 = st.columns(3)

with col1:
    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.1
    )

with col2:
    physical_activity = st.number_input(
        "Physical Activity (hours/day)",
        min_value=0.0,
        max_value=24.0,
        value=2.0,
        step=0.1
    )

with col3:
    sleep_hours = st.number_input(
        "Sleep Hours per Night",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.1
    )


st.divider()


# =========================================================
# PREDICTION BUTTON
# =========================================================

predict = st.button(
    "🔮 Predict Mental Health Score",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict:

    # -----------------------------------------------------
    # CREATE INPUT DATAFRAME
    # -----------------------------------------------------

    input_data = pd.DataFrame({
        "Study_Hours": [study_hours],
        "Age": [age],
        "Avg_Daily_Usage_Hours": [avg_daily_usage],
        "Daily_Unlocks": [daily_unlocks],
        "Physical_Activity_Hours": [physical_activity],
        "Sleep_Hours_Per_Night": [sleep_hours],
        "Stress_Level": [stress_level],
        "Gender": [gender],
        "Academic_Level": [academic_level],
        "Most_Used_Platform": [most_used_platform],
        "Purpose_Of_Use": [purpose_of_use],
        "Country": [country]
    })


    # -----------------------------------------------------
    # MAKE PREDICTION
    # -----------------------------------------------------

    prediction = model.predict(input_data)[0]


    # Keep displayed value within 0–10
    prediction = max(0, min(10, prediction))


    # -----------------------------------------------------
    # DISPLAY RESULT
    # -----------------------------------------------------

    st.divider()

    st.header("🎯 Prediction Result")

    score_col1, score_col2, score_col3 = st.columns([1, 2, 1])

    with score_col2:

        st.metric(
            label="🧠 Estimated Mental Health Score",
            value=f"{prediction:.2f} / 10"
        )


    # Progress bar

    st.progress(
        float(prediction / 10)
    )


    # -----------------------------------------------------
    # INTERPRETATION
    # -----------------------------------------------------

    if prediction >= 7:

        st.success(
            f"🌟 Score: {prediction:.2f} / 10\n\n"
            "The model estimates a relatively higher "
            "mental-health score."
        )

    elif prediction >= 5:

        st.info(
            f"📊 Score: {prediction:.2f} / 10\n\n"
            "The model estimates a moderate "
            "mental-health score."
        )

    else:

        st.warning(
            f"⚠️ Score: {prediction:.2f} / 10\n\n"
            "The model estimates a relatively lower "
            "mental-health score."
        )


    # -----------------------------------------------------
    # DISCLAIMER
    # -----------------------------------------------------

    st.caption(
        "⚠️ This prediction is generated by a machine-learning "
        "model and is not a medical diagnosis or clinical assessment."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Built with Python • Scikit-learn • Random Forest • Streamlit"
)