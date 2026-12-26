"""
Activity 1B - Comparing well known ML algorithms on a healthcare problem
Dataset: Breast Cancer Wisconsin (Diagnostic), shipped with scikit-learn
Extra: Linear Regression on the scikit-learn Diabetes progression dataset
"""
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, mean_absolute_error,
                             mean_squared_error, r2_score)

RANDOM_STATE = 42

# ---------- Part 1: classification of tumours ----------
data = load_breast_cancer()
X, y = data.data, data.target          # 1 = benign, 0 = malignant
y = 1 - y                              # make 1 = malignant (the case we care about)
print("Breast cancer dataset:", X.shape, "| malignant:", y.sum(), "| benign:", (y == 0).sum())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

models = {
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=RANDOM_STATE)),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    pred_time = (time.perf_counter() - t0) * 1000
    proba = (model.decision_function(X_test) if hasattr(model, "decision_function")
             else model.predict_proba(X_test)[:, 1])
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    rows.append({
        "Algorithm": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, proba),
        "CV mean": cv_scores.mean(),
        "CV std": cv_scores.std(),
        "Train ms": train_time,
        "Predict ms": pred_time,
    })

results = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\nTest set size:", len(y_test))
print(results.round(4).to_string(index=False))
results.to_csv("outputs/activity1_results.csv", index=False)

# ---------- Part 2: linear regression on disease progression ----------
d = load_diabetes()
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    d.data, d.target, test_size=0.25, random_state=RANDOM_STATE)
lin = LinearRegression().fit(Xr_train, yr_train)
pr = lin.predict(Xr_test)
print("\nLinear Regression - diabetes progression (442 patients)")
print("MAE :", round(mean_absolute_error(yr_test, pr), 2))
print("RMSE:", round(mean_squared_error(yr_test, pr) ** 0.5, 2))
print("R2  :", round(r2_score(yr_test, pr), 3))
coef = pd.Series(lin.coef_, index=d.feature_names).sort_values(key=abs, ascending=False)
print("Strongest coefficients:\n", coef.head(4).round(1).to_string())
