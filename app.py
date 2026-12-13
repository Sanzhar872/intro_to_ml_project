from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Risk Predictor — Team 53",
    page_icon="❤️",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Constants, Label Mappings & Demo Presets (from held-out test set)
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "model.joblib"

SEX_OPTIONS = {
    0.0: "Female (0)",
    1.0: "Male (1)",
}

CP_OPTIONS = {
    1.0: "Typical angina (1)",
    2.0: "Atypical angina (2)",
    3.0: "Non-anginal pain (3)",
    4.0: "Asymptomatic (4)",
}

BINARY_OPTIONS = {
    0.0: "No (0)",
    1.0: "Yes (1)",
}

RESTECG_OPTIONS = {
    0.0: "Normal (0)",
    1.0: "ST-T wave abnormality (1)",
    2.0: "Left ventricular hypertrophy (2)",
}

SLOPE_OPTIONS = {
    1.0: "Upsloping (1)",
    2.0: "Flat (2)",
    3.0: "Downsloping (3)",
}

THAL_OPTIONS = {
    3.0: "Normal (3)",
    6.0: "Fixed defect (6)",
    7.0: "Reversible defect (7)",
}

# Real held-out test-set examples illustrating our Week 1 hypothesis:
# Patient #89 has higher chol/trestbps yet low risk; Patient #62 has lower
# chol/trestbps yet severe exercise-test & chest-pain signals and high risk.
PRESET_LOW_RISK = {
    "age": 51,
    "sex": 0.0,
    "cp": 3.0,
    "trestbps": 130,
    "chol": 256,
    "fbs": 0.0,
    "restecg": 2.0,
    "thalach": 149,
    "exang": 0.0,
    "oldpeak": 0.5,
    "slope": 1.0,
    "ca": 0,
    "thal": 3.0,
}

PRESET_HIGH_RISK = {
    "age": 58,
    "sex": 1.0,
    "cp": 4.0,
    "trestbps": 128,
    "chol": 216,
    "fbs": 0.0,
    "restecg": 2.0,
    "thalach": 131,
    "exang": 1.0,
    "oldpeak": 2.2,
    "slope": 2.0,
    "ca": 3,
    "thal": 7.0,
}


# ---------------------------------------------------------------------------
# Model Loading & Input Builder
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model file not found at: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def build_input_df(values: dict) -> pd.DataFrame:
    """Create a 1-row DataFrame matching the training schema and age_group bins."""
    df = pd.DataFrame(
        [
            {
                "age": float(values["age"]),
                "sex": float(values["sex"]),
                "cp": float(values["cp"]),
                "trestbps": float(values["trestbps"]),
                "chol": float(values["chol"]),
                "fbs": float(values["fbs"]),
                "restecg": float(values["restecg"]),
                "thalach": float(values["thalach"]),
                "exang": float(values["exang"]),
                "oldpeak": float(values["oldpeak"]),
                "slope": float(values["slope"]),
                "ca": float(values["ca"]),
                "thal": float(values["thal"]),
            }
        ]
    )
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 40, 55, 70, 100],
        labels=["Under 40", "40-55", "56-70", "Over 70"],
    )
    return df


def init_state():
    for key, val in PRESET_LOW_RISK.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset: dict, label: str):
    for key, val in preset.items():
        st.session_state[key] = val
    st.session_state["active_preset"] = label


# ---------------------------------------------------------------------------
# Sidebar — Model Summary (for live demo & examiner Q&A)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("About the Model")
    st.markdown(
        "**Team 53** — Introduction to Machine Learning\n"
        "- Turkebay Madina (`24B130706`)\n"
        "- Tazhenov Nurbek (`24B030129`)\n"
        "- Saparkhan Sanzhar (`24B031998`)"
    )
    st.divider()
    st.markdown(
        "**Pipeline:** `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, "
        "`OneHotEncoder`) + `LogisticRegression`\n\n"
        "**Dataset:** UCI Heart Disease (Cleveland), 303 patients (242 train / 61 test)."
    )
    st.markdown("**Performance (Logistic Regression):**")
    st.markdown(
        "| Metric | Test (`n=61`) | 5-Fold CV (`n=242`) |\n"
        "| --- | --- | --- |\n"
        "| Accuracy | `0.8689` | `0.8345 ± 0.0200` |\n"
        "| Precision | `0.8125` | — |\n"
        "| Recall | `0.9286` | — |\n"
        "| **F1-Score** | **`0.8667`** | **`0.8130 ± 0.0186`** |"
    )
    st.caption(
        "Chosen for deployment as our most stable model across 5-fold stratified "
        "cross-validation. Loaded from `model.joblib` without retraining."
    )

# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
init_state()
model = load_model()

st.title("❤️ Heart Disease Risk Predictor")
st.write(
    "This web app predicts whether a patient is likely to have **heart disease** "
    "based on 13 routine clinical and exercise stress-test measurements from the "
    "UCI Cleveland Heart Disease dataset, using our trained Logistic Regression pipeline."
)

# Quick demo presets
st.caption("Quick examples from the held-out test set (you can edit any value below):")
pcol1, pcol2 = st.columns(2)
with pcol1:
    st.button(
        "Load Low-Risk Example",
        on_click=apply_preset,
        args=(PRESET_LOW_RISK, "Low-Risk Example (Test Patient #89)"),
        width="stretch",
    )
with pcol2:
    st.button(
        "Load High-Risk Example",
        on_click=apply_preset,
        args=(PRESET_HIGH_RISK, "High-Risk Example (Test Patient #62)"),
        width="stretch",
    )

active_preset = st.session_state.pop("active_preset", None)
if active_preset:
    st.info(f"Loaded preset: **{active_preset}**. Click **Predict** below to see the result.")

st.divider()

# ---------------------------------------------------------------------------
# Input Form Sections
# ---------------------------------------------------------------------------
st.subheader("1. Patient Demographics & Chest Pain")
c1, c2, c3 = st.columns(3)
with c1:
    age = st.slider(
        "Age (years)",
        min_value=18,
        max_value=100,
        key="age",
        help="Age in years. Automatically mapped to age_group (Under 40, 40-55, 56-70, Over 70).",
    )
with c2:
    sex = st.selectbox(
        "Sex",
        options=list(SEX_OPTIONS.keys()),
        format_func=lambda x: SEX_OPTIONS[x],
        key="sex",
    )
with c3:
    cp = st.selectbox(
        "Chest pain type (cp)",
        options=list(CP_OPTIONS.keys()),
        format_func=lambda x: CP_OPTIONS[x],
        key="cp",
        help="Asymptomatic (4) is strongly associated with heart disease in the Cleveland dataset.",
    )

st.divider()

st.subheader("2. Resting Clinical Measurements")
c4, c5 = st.columns(2)
with c4:
    trestbps = st.number_input(
        "Resting blood pressure — trestbps (mm Hg)",
        min_value=80,
        max_value=220,
        step=1,
        key="trestbps",
    )
    fbs = st.selectbox(
        "Fasting blood sugar > 120 mg/dL (fbs)",
        options=list(BINARY_OPTIONS.keys()),
        format_func=lambda x: BINARY_OPTIONS[x],
        key="fbs",
    )
with c5:
    chol = st.number_input(
        "Serum cholesterol — chol (mg/dL)",
        min_value=100,
        max_value=600,
        step=1,
        key="chol",
    )
    restecg = st.selectbox(
        "Resting ECG results (restecg)",
        options=list(RESTECG_OPTIONS.keys()),
        format_func=lambda x: RESTECG_OPTIONS[x],
        key="restecg",
    )

st.divider()

st.subheader("3. Exercise Stress-Test & Diagnostic Results")
c6, c7 = st.columns(2)
with c6:
    thalach = st.slider(
        "Max heart rate achieved — thalach (bpm)",
        min_value=60,
        max_value=220,
        key="thalach",
    )
    oldpeak = st.number_input(
        "ST depression induced by exercise (oldpeak)",
        min_value=0.0,
        max_value=7.0,
        step=0.1,
        format="%.1f",
        key="oldpeak",
    )
    ca = st.slider(
        "Major vessels colored by fluoroscopy (ca)",
        min_value=0,
        max_value=3,
        key="ca",
    )
with c7:
    exang = st.selectbox(
        "Exercise-induced angina (exang)",
        options=list(BINARY_OPTIONS.keys()),
        format_func=lambda x: BINARY_OPTIONS[x],
        key="exang",
    )
    slope = st.selectbox(
        "Slope of peak exercise ST segment (slope)",
        options=list(SLOPE_OPTIONS.keys()),
        format_func=lambda x: SLOPE_OPTIONS[x],
        key="slope",
    )
    thal = st.selectbox(
        "Thallium stress-test result (thal)",
        options=list(THAL_OPTIONS.keys()),
        format_func=lambda x: THAL_OPTIONS[x],
        key="thal",
    )

st.divider()

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if st.button("Predict", type="primary", width="stretch"):
    input_df = build_input_df(
        {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
    )

    prediction = int(model.predict(input_df)[0])
    prob_disease = float(model.predict_proba(input_df)[0][1])
    prob_healthy = 1.0 - prob_disease

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(
            f"**Prediction: Heart Disease Likely (High Risk)** — "
            f"Estimated probability: **{prob_disease * 100:.1f}%**"
        )
    else:
        st.success(
            f"**Prediction: No Heart Disease (Low Risk)** — "
            f"Estimated probability of heart disease: **{prob_disease * 100:.1f}%**"
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Class", "1 (Disease)" if prediction == 1 else "0 (No Disease)")
    m2.metric("Disease Probability", f"{prob_disease * 100:.1f}%")
    m3.metric("Derived Age Group", str(input_df["age_group"].iloc[0]))

    st.progress(prob_disease, text=f"Estimated Heart Disease Risk: {prob_disease * 100:.1f}%")

    with st.expander("View input features sent to the pipeline"):
        st.dataframe(input_df, width="stretch", hide_index=True)

st.caption(
    "Disclaimer: This application is an educational project for Introduction to Machine "
    "Learning (Team 53) and must not be used for medical diagnosis or clinical decisions."
)
