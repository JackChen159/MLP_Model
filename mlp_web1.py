import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin


class ThresholdClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.classes_ = self.estimator.classes_
        return self

    def predict(self, X):
        proba = self.estimator.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


st.set_page_config(page_title="Early Anti-TB Drug-Induced Liver Injury Risk Predictor", layout="wide")

# ============ model setup ============
MODEL_CONFIGS = {
    "General (All Patients)": {
        "model_path":      r'D:\python_document\MLP261127.pkl',
        "scaler_path":     r'D:\python_document\standardizer_all261127.pkl',
        "background_path": r'D:/肺科数据/药物性肝损/清洗数据/20241115/x_test_all261127_standard.csv',
        "features": ['ALT', 'INR', 'PT', 'Albumin', 'AST', 'hCRP', 'age', 'MLR', 'PAR'],
    },
    "Elderly Subgroup (Age >= 60)": {
        "model_path":      r'D:\python_document\MLP_old261130.pkl',
        "scaler_path":     r'D:\python_document\standardizer_old261130.pkl',
        "background_path": r'D:/肺科数据/药物性肝损/清洗数据/20241115/x_test_old261127_standard.csv',
        "features": ['ALT', 'Albumin', 'PT', 'INR', 'AST', 'Hemoglobin', 'hCRP'],
    },
}


# ============ Characteristics ============
LABELS = {
    'ALT':        ('ALT (U/L)'),
    'INR':        ('INR'),
    'PT':         ('PT (s)'),
    'Albumin':    ('Albumin (g/L)'),
    'AST':        ('AST (U/L)'),
    'hCRP':       ('hCRP (mg/L)'),
    'age':        ('Age (years)'),
    'MLR':        ('MLR'),
    'PAR':        ('PAR'),
    'Hemoglobin': ('Hemoglobin (g/L)'),
}

# ============ model resource ============
@st.cache_resource
def load_artifacts(model_name: str):
    cfg = MODEL_CONFIGS[model_name]
    model  = joblib.load(cfg["model_path"])
    scaler = joblib.load(cfg["scaler_path"])
    return model, scaler


@st.cache_data
def load_background(model_name: str):
    cfg = MODEL_CONFIGS[model_name]
    df = pd.read_csv(cfg["background_path"])
    return df[cfg["features"]].copy()


@st.cache_resource
def get_explainer_cached(model_name: str, _model, _background):
    predict_positive = lambda x: _model.predict_proba(x)[:, 1]
    return shap.KernelExplainer(predict_positive, _background)

# ============ Reference range ============
def get_reference(scaler, features, background_df):
    ref = {}
    mean_arr  = np.ravel(scaler.mean_)
    scale_arr = np.ravel(scaler.scale_)
    scaler_names = list(getattr(scaler, "feature_names_in_", features))

    for f in features:
        i = scaler_names.index(f) if f in scaler_names else features.index(f)
        mu    = float(mean_arr[i])
        sigma = float(scale_arr[i])

        z_vals = background_df[f].dropna().values
        if z_vals.size == 0:
            ref[f] = dict(mean=mu, median=mu, lo=None, hi=None)
            continue

        raw = z_vals * sigma + mu
        median_val = float(np.median(raw))
        ref[f] = dict(
            mean   = mu,                              
            median = median_val,                    
            lo     = float(np.percentile(raw, 5)),
            hi     = float(np.percentile(raw, 95)),
        )
    return ref


# ============ title============
st.title("Early Anti-TB Drug-Induced Liver Injury Risk Predictor")
st.caption("Select the appropriate model, enter the indicators, and the model will output the predicted probability of a positive result.")


# ============ model select============
model_choice = st.radio(
    "**Select Model**",
    options=list(MODEL_CONFIGS.keys()),
    horizontal=True,
)

cfg      = MODEL_CONFIGS[model_choice]
FEATURES = cfg["features"]


model, scaler   = load_artifacts(model_choice)
background_data = load_background(model_choice)
explainer       = get_explainer_cached(model_choice, model, background_data)
ref = get_reference(scaler, FEATURES, background_data)

# ============ input_form============
with st.form("input_form", clear_on_submit=False):
    cols = st.columns(3)
    inputs = {}
    for i, f in enumerate(FEATURES):
        label = LABELS[f]
        col = cols[i % 3]
        inputs[f] = col.number_input(
            label=label,
            value=float(ref[f]['median']),
            step=0.01,
            format="%.4f",
            key=f"input__{model_choice}__{f}",   #  widget
            help= (f"Reference range approximately {ref[f]['lo']:.2f} ~ {ref[f]['hi']:.2f}"
                         if ref[f]['lo'] is not None else ""),
        )
    submitted = st.form_submit_button("Predict", use_container_width=True)
    
st.divider()

# ============ predict ============
if submitted:
    X = pd.DataFrame([[inputs[f] for f in FEATURES]], columns=FEATURES)
    X_scaled = scaler.transform(X)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X_scaled)[0, 1])
    else:
        score = float(model.decision_function(X_scaled).ravel()[0])
        prob = 1 / (1 + np.exp(-score))

    # ThresholdClassifier threshold
    threshold = float(getattr(model, "threshold", 0.5))
    label = "High Risk" if prob >= threshold else "Low Risk"

    st.subheader("Predicted Result")
    st.caption(f"Model used: **{model_choice}** ｜ Threshold: {threshold:.4f}")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.metric("Predicted Positive Probability", f"{prob:.2%}")
        st.progress(min(max(prob, 0.0), 1.0))
        st.markdown(f"**Risk Stratification：** {label}")

    # ============ SHAP waterfall ============
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURES)
    shap_values = explainer.shap_values(X_scaled_df)[0]
    explanation = shap.Explanation(
        values        = shap_values,
        base_values   = float(explainer.expected_value),
        data          = X.iloc[0].values,     
        feature_names = FEATURES,
    )

    fig = plt.figure(figsize=(5, 2.8 if len(FEATURES) <= 7 else 3.2), dpi=200)
    shap.plots.waterfall(explanation, max_display=len(FEATURES), show=False)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    

st.divider()
st.caption("This tool is intended solely for research and ancillary reference and does not replace clinical diagnosis.")