import pandas as pd
import streamlit as st

import predictor as P

st.set_page_config(page_title="SmartHeart", page_icon="❤️", layout="centered")
st.title("❤️ SmartHeart")
st.caption("AI-assisted heart disease risk screening. Not a medical diagnosis.")

if not P.artifacts_exist():
    st.error("Model files not found. Run `python train.py` and commit "
             "model.joblib, scaler.joblib and metrics.json.")
    st.stop()

CP = {"ASY": "Asymptomatic", "ATA": "Atypical angina", "NAP": "Non-anginal pain", "TA": "Typical angina"}
ECG = {"Normal": "Normal", "ST": "ST-T wave abnormality", "LVH": "Left ventricular hypertrophy"}
SLOPE = {"Up": "Upsloping", "Flat": "Flat", "Down": "Downsloping"}
YN = {"N": "No", "Y": "Yes"}
SEX = {"M": "Male", "F": "Female"}


def show_result(p: float):
    band = P.risk_band(p)
    st.metric("Estimated risk of heart disease", f"{p * 100:.0f}%")
    st.progress(min(max(p, 0.0), 1.0))
    msg = {"Low": st.success, "Moderate": st.warning, "High": st.error}[band]
    msg(f"{band} risk band")
    st.caption("This is a screening aid trained on 918 patient records. "
               "It does not replace a doctor. If you have symptoms, seek medical care.")


tab1, tab2, tab3 = st.tabs(["Check a patient", "Batch (CSV)", "Model info"])

with tab1:
    with st.form("single"):
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 18, 100, 54)
        sex = c2.selectbox("Sex", list(SEX), format_func=SEX.get)
        cp = c1.selectbox("Chest pain type", list(CP), format_func=CP.get)
        bp = c2.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
        chol = c1.number_input("Cholesterol (mg/dl)", 0, 700, 220,
                               help="The training data uses 0 when cholesterol was not measured.")
        fbs = c2.checkbox("Fasting blood sugar > 120 mg/dl")
        ecg = c1.selectbox("Resting ECG", list(ECG), format_func=ECG.get)
        hr = c2.number_input("Max heart rate", 60, 220, 140)
        ang = c1.selectbox("Exercise-induced angina", list(YN), format_func=YN.get)
        old = c2.number_input("Oldpeak (ST depression)", -3.0, 7.0, 1.0, step=0.1)
        slope = c1.selectbox("ST slope", list(SLOPE), format_func=SLOPE.get)
        go = st.form_submit_button("Predict", type="primary")
    if go:
        row = pd.DataFrame([{
            "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp,
            "Cholesterol": chol, "FastingBS": int(fbs), "RestingECG": ecg,
            "MaxHR": hr, "ExerciseAngina": ang, "Oldpeak": old, "ST_Slope": slope}])
        show_result(float(P.predict_proba(row)[0]))

with tab2:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in P.FEATURES))
    template = pd.DataFrame([[54, "M", "ASY", 130, 220, 0, "Normal", 140, "N", 1.0, "Flat"]],
                            columns=P.FEATURES)
    st.download_button("Download CSV template", template.to_csv(index=False), "template.csv")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            data = pd.read_csv(up)
            probs = P.predict_proba(data)
            out = data.copy()
            out["risk_probability"] = probs.round(3)
            out["risk_band"] = [P.risk_band(p) for p in probs]
            st.dataframe(out, use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False), "predictions.csv")
        except ValueError as e:
            st.error(str(e))

with tab3:
    m = P.load_metrics()
    if m:
        st.write(f"**Model:** {m['model']}  \n**Data:** {m['n_total']} patients "
                 f"({m['n_train']} train / {m['n_test']} test)")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
        b.metric("Precision", f"{m['precision'] * 100:.1f}%")
        c.metric("Recall", f"{m['recall'] * 100:.1f}%")
        d.metric("F1", f"{m['f1'] * 100:.1f}%")
        cm = m["confusion"]
        st.write("Confusion matrix on the held-out test set")
        st.dataframe(pd.DataFrame([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                                  index=["Actual: no disease", "Actual: disease"],
                                  columns=["Predicted: no", "Predicted: yes"]))
    else:
        st.info("metrics.json not found.")
