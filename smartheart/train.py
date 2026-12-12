"""Re-creates the heart.ipynb pipeline and saves deployable artifacts.

Usage:  python train.py            (full grid search, same as the notebook)
        python train.py --quick    (small grid, just to test the pipeline)
Needs heart.csv in this folder.
"""
import json
import sys

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import predictor as P

quick = "--quick" in sys.argv
df = pd.read_csv(P.BASE / "heart.csv")
y = df["HeartDisease"]
x = P.encode(df.drop(columns="HeartDisease"))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=44, shuffle=True)

scaler = StandardScaler().fit(x_train[P.SCALE_COLS])
x_train = P.scale(x_train, scaler)
x_test = P.scale(x_test, scaler)

grid = ({"C": [1, 10], "gamma": [0.1, 0.01], "kernel": ["rbf"]} if quick else
        {"C": [0.1, 1, 10, 100], "gamma": [1, 0.1, 0.01, 0.001],
         "kernel": ["rbf", "poly", "sigmoid"]})
search = GridSearchCV(SVC(), grid, cv=5, n_jobs=-1).fit(x_train, y_train)
best = search.best_params_
print("Best parameters:", best)

# Same SVC hyper-parameters as the notebook, wrapped with Platt calibration
# so the app can show a risk percentage instead of only a yes/no label.
model = CalibratedClassifierCV(SVC(**best), method="sigmoid", cv=5, ensemble=False).fit(x_train, y_train)

proba = model.predict_proba(x_test)[:, 1]
pred = (proba >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "model": f"SVC({', '.join(f'{k}={v}' for k, v in best.items())})",
    "n_total": int(len(df)), "n_train": int(len(x_train)), "n_test": int(len(x_test)),
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "precision": round(float(precision_score(y_test, pred)), 4),
    "recall": round(float(recall_score(y_test, pred)), 4),
    "f1": round(float(f1_score(y_test, pred)), 4),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "sklearn_version": sklearn.__version__,
}
joblib.dump(model, P.MODEL_PATH)
joblib.dump(scaler, P.SCALER_PATH)
P.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print(f"\nPut this line in requirements.txt:  scikit-learn=={sklearn.__version__}")
