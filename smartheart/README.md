# SmartHeart ❤️ — deployment guide

Live app: Streamlit. Every prediction runs the trained SVM model on the inputs
(no hard-coded results). Batch CSV upload is supported too.

## 1) Train (once, on your machine)
Put `heart.csv` (the same file used in heart.ipynb) next to `train.py`, then:

    pip install -r requirements.txt
    python train.py

This creates `model.joblib`, `scaler.joblib`, `metrics.json` and prints the exact
`scikit-learn==X.Y.Z` line. Put that line in `requirements.txt`
(so the server uses the same version that saved the model).

## 2) Test locally

    streamlit run app.py

## 3) Deploy free on Streamlit Community Cloud
1. Create a GitHub repo and upload: `app.py`, `predictor.py`, `train.py`,
   `requirements.txt`, `model.joblib`, `scaler.joblib`, `metrics.json`, `heart.csv`.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`, then **Deploy**.
4. After ~2 minutes you get a public link like `https://smartheart.streamlit.app`.
   Put this link and a QR code on the last slide.

## Notes
- Encoding matches the notebook (LabelEncoder = alphabetical codes), scaling only
  on Age, RestingBP, Cholesterol, MaxHR, Oldpeak.
- Cholesterol = 0 means "not measured" in this dataset; the model was trained with it.
- Probability comes from Platt calibration on the same tuned SVC (C=10, gamma=0.01, rbf).
- Screening aid only, not a diagnosis.
