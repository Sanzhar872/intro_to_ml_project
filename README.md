# Heart Disease Risk Predictor — Team 53

Web application for predicting heart disease risk from routine clinical and exercise-test measurements, built for the **Introduction to Machine Learning** final exam live demo.

> **Live Demo:** _Coming soon (Streamlit Community Cloud)_

## Team 53

- **Turkebay Madina** (`25B130706`)
- **Tazhenov Nurbek** (`24B030129`)
- **Saparkhan Sanzhar** (`24B031998`)

## Problem & Dataset

- **Dataset:** [UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) — 303 patient records, 13 clinical and exercise-test features, and 1 target column (`num`).
- **Task:** Binary classification (`0` = No heart disease, `1` = Heart disease present, converted from original severity grades `1–4`).
- **Class Balance:** 164 negative (54%) vs. 139 positive (46%).

### Input Features

| Feature | Description | Type |
| --- | --- | --- |
| `age` | Patient age (years) | Numerical |
| `sex` | Biological sex (`0` = Female, `1` = Male) | Categorical |
| `cp` | Chest pain type (`1`–`4`, where `4` = asymptomatic) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Numerical |
| `chol` | Serum cholesterol (mg/dL) | Numerical |
| `fbs` | Fasting blood sugar > 120 mg/dL (`0` = No, `1` = Yes) | Categorical |
| `restecg` | Resting ECG results (`0`, `1`, `2`) | Categorical |
| `thalach` | Maximum heart rate achieved during exercise | Numerical |
| `exang` | Exercise-induced angina (`0` = No, `1` = Yes) | Categorical |
| `oldpeak` | ST depression induced by exercise relative to rest | Numerical |
| `slope` | Slope of the peak exercise ST segment (`1`, `2`, `3`) | Categorical |
| `ca` | Number of major vessels colored by fluoroscopy (`0`–`3`) | Numerical |
| `thal` | Thallium stress-test result (`3` = normal, `6` = fixed defect, `7` = reversible defect) | Categorical |

In preprocessing, an `age_group` feature (`Under 40`, `40-55`, `56-70`, `Over 70`) is also derived from `age`.

## Model

We deploy **Logistic Regression** inside a leakage-free `scikit-learn` `Pipeline` with a `ColumnTransformer`:

- **Numerical features** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): median imputation (`SimpleImputer`) + `StandardScaler`
- **Vessel count** (`ca`): most-frequent imputation + `StandardScaler`
- **Categorical features** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`, `age_group`): most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
- **Classifier:** `LogisticRegression(max_iter=1000, random_state=42)`

Although KNN (`k=7`) scored higher on the single 61-patient test split, **Logistic Regression** achieved the highest and most stable performance in 5-fold stratified cross-validation on the 242 training samples and was recommended in our final report for deployment:

| Metric | Held-out Test Set (`n = 61`) | 5-Fold Stratified CV (`n = 242`) |
| --- | --- | --- |
| **Accuracy** | `0.8689` | `0.8345 ± 0.0200` |
| **Precision** | `0.8125` | — |
| **Recall** | `0.9286` | — |
| **F1-Score** | `0.8667` | `0.8130 ± 0.0186` |

## Planned App & Deployment Structure

Following the course deployment guide, this repository will contain:

- `app.py` — Streamlit web interface loading the saved pipeline (no retraining on startup) with user inputs and a **Predict** button
- `model.joblib` — Serialized trained `scikit-learn` `Pipeline`
- `requirements.txt` — Pinned Python dependencies (`streamlit`, `scikit-learn`, `pandas`, `joblib`) matching the training environment
- `README.md` — Project overview and setup instructions

### Running Locally (once app files are added)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

This application is built strictly for educational purposes as part of an introductory machine learning course and must **not** be used for medical diagnosis or clinical decision-making.

## References

- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
