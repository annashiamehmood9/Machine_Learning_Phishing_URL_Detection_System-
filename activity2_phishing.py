"""
Activity 2 - Malicious (phishing) URL detection with the PhiUSIIL dataset
Prasad and Chandra (2024), UCI Machine Learning Repository, 235,795 URLs
Target used here: 1 = phishing, 0 = legitimate (the original file uses the opposite)
"""
import time, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     GroupShuffleSplit, learning_curve, validation_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve,
                             precision_recall_curve, classification_report)
import os
ITER = int(os.environ.get("ITER", "2"))   # 1 = full URL features, 2 = host name only (final)
if ITER == 1:
    from url_features import extract, FEATURE_NAMES, registered_domain, normalise
else:
    from url_features import extract_host as extract, HOST_FEATURE_NAMES as FEATURE_NAMES, registered_domain, normalise

RS = 42
PRE = "iter1_" if ITER == 1 else ""            # iteration 1 saves to its own files
FIG = "figures/iter1/" if ITER == 1 else "figures/"
os.makedirs(FIG, exist_ok=True)
pd.set_option("display.width", 200)
GREY, DARK, ACCENT = "#a39a9c", "#2b2b2b", "#6e1f2f"

def line(t): print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)

def scores(y, pred, proba):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC AUC": roc_auc_score(y, proba)}

# ------------------------------------------------------------------ STAGE 1
line("STAGE 1 - Load and inspect the data")
df = pd.read_csv("../data/PhiUSIIL.csv", encoding="utf-8-sig")
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Original label counts (1 = legitimate, 0 = phishing):")
print(df["label"].value_counts().to_string())
print("Duplicate URLs:", int(df["URL"].duplicated().sum()))

# ------------------------------------------------------------------ STAGE 2
line("STAGE 2 - Clean the data")
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
df["is_phishing"] = 1 - df["label"]
print("Rows after removing duplicate URLs:", len(df))
print(df["is_phishing"].value_counts().rename({0: "legitimate", 1: "phishing"}).to_string())
starts = df["URL"].str.lower().str.startswith("https://www.")
print("Share starting with 'https://www.' -> legitimate: %.3f | phishing: %.3f"
      % (starts[df.is_phishing == 0].mean(), starts[df.is_phishing == 1].mean()))

# ------------------------------------------------------------------ STAGE 3
line("STAGE 3 - Leakage check: one feature at a time")
leak = {}
sample = df.sample(40000, random_state=RS)
for col in ["URLSimilarityIndex", "NoOfExternalRef", "LineOfCode", "IsHTTPS", "URLLength"]:
    m = DecisionTreeClassifier(max_depth=2).fit(sample[[col]], sample.is_phishing)
    leak[col] = accuracy_score(sample.is_phishing, m.predict(sample[[col]]))
    print(f"{col:22s} alone gives accuracy {leak[col]:.4f}")

# ------------------------------------------------------------------ STAGE 4
line(f"STAGE 4 - Feature engineering (iteration {ITER}: " + ("full URL" if ITER == 1 else "host name only") + ")")
t0 = time.perf_counter()
X_url = pd.DataFrame([extract(u) for u in df["URL"]], columns=FEATURE_NAMES)
df["tld"] = [normalise(u).split("/")[0].split(":")[0].split(".")[-1] for u in df["URL"]]
df["reg_domain"] = [registered_domain(u) for u in df["URL"]]
print(f"Built {X_url.shape[1]} features for {len(X_url)} URLs in {time.perf_counter()-t0:.1f}s")
y = df["is_phishing"].values

# ------------------------------------------------------------------ STAGE 5
line("STAGE 5 - Split into training (80%) and test (20%) sets")
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.20,
                                       stratify=y, random_state=RS)
# TLD risk score = share of phishing URLs for each top level domain, with smoothing.
# Leakage control:
#  - training rows get OUT-OF-FOLD values (5 folds), so a row's own label never
#    contributes to its own score
#  - test rows get the mapping learnt from ALL training rows
#  - a TLD never seen in training falls back to the overall training phishing rate
def tld_risk_table(rows):
    g = df.iloc[rows].groupby("tld")["is_phishing"].agg(["sum", "count"])
    prior = df.iloc[rows]["is_phishing"].mean()
    return ((g["sum"] + 20 * prior) / (g["count"] + 20)).to_dict(), prior

def oof_tld_risk(train_rows, other_rows):
    out = pd.Series(np.nan, index=range(len(df)))
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    for fit_part, enc_part in kf.split(train_rows, y[train_rows]):
        table, pr = tld_risk_table(train_rows[fit_part])
        rows = train_rows[enc_part]
        out.iloc[rows] = df["tld"].iloc[rows].map(table).fillna(pr).values
    table, pr = tld_risk_table(train_rows)
    out.iloc[other_rows] = df["tld"].iloc[other_rows].map(table).fillna(pr).values
    return out.values, table, pr

X_url["tld_risk"], tld_table, prior = oof_tld_risk(idx_train, idx_test)
unseen = (~df["tld"].iloc[idx_test].isin(tld_table.keys())).sum()
print("TLD risk: out-of-fold for training rows, training mapping for test rows")
print("Test URLs with a TLD never seen in training (fallback used):", int(unseen))
FEATS = FEATURE_NAMES + ["tld_risk"]
X_tr, X_te = X_url.iloc[idx_train][FEATS], X_url.iloc[idx_test][FEATS]
y_tr, y_te = y[idx_train], y[idx_test]
print("Training set:", X_tr.shape, "| phishing share %.3f" % y_tr.mean())
print("Test set    :", X_te.shape, "| phishing share %.3f" % y_te.mean())

# ------------------------------------------------------------------ STAGE 6
line("STAGE 6 - Train and compare candidate algorithms")
candidates = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=RS),
    "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=2,
                                            n_jobs=-1, random_state=RS),
}
rows, fitted = [], {}
for name, model in candidates.items():
    t0 = time.perf_counter()
    if name.startswith("KNN"):   # KNN is slow at prediction time, so train it on 60k rows
        sub = np.random.RandomState(RS).choice(len(X_tr), 60000, replace=False)
        model.fit(X_tr.iloc[sub], y_tr[sub])
    else:
        model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = model.predict_proba(X_te)[:, 1]
    pred_s = time.perf_counter() - t0
    pred = (proba >= 0.5).astype(int)
    tr_pred = model.predict(X_tr.iloc[:50000])
    r = {"Algorithm": name, **scores(y_te, pred, proba),
         "Train acc": accuracy_score(y_tr[:50000], tr_pred), "Fit s": fit_s, "Predict s": pred_s}
    rows.append(r); fitted[name] = model
    print(f"{name:20s} test acc {r['Accuracy']:.4f} | F1 {r['F1']:.4f} | fit {fit_s:.1f}s")
comp = pd.DataFrame(rows)
print("\n" + comp.round(4).to_string(index=False))
comp.to_csv(f"outputs/{PRE}model_comparison.csv", index=False)

rf = fitted["Random Forest"]
proba_rf = rf.predict_proba(X_te)[:, 1]
pred_rf = (proba_rf >= 0.5).astype(int)
cm = confusion_matrix(y_te, pred_rf)
print("\nRandom Forest classification report:")
print(classification_report(y_te, pred_rf, target_names=["legitimate", "phishing"], digits=4))
print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

# ------------------------------------------------------------------ STAGE 7
line("STAGE 7 - Comparison: model using all 50 numeric dataset features")
num_cols = [c for c in df.select_dtypes("number").columns if c not in ("label", "is_phishing")]
Xf_tr, Xf_te = df.iloc[idx_train][num_cols], df.iloc[idx_test][num_cols]
rf_full = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RS).fit(Xf_tr, y_tr)
p_full = rf_full.predict_proba(Xf_te)[:, 1]
full_s = scores(y_te, (p_full >= .5).astype(int), p_full)
print("All features   :", {k: round(v, 4) for k, v in full_s.items()})
no_sim = [c for c in num_cols if c != "URLSimilarityIndex"]
rf_ns = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RS).fit(Xf_tr[no_sim], y_tr)
p_ns = rf_ns.predict_proba(Xf_te[no_sim])[:, 1]
ns_s = scores(y_te, (p_ns >= .5).astype(int), p_ns)
print("Without URLSimilarityIndex:", {k: round(v, 4) for k, v in ns_s.items()})
top_full = pd.Series(rf_full.feature_importances_, index=num_cols).sort_values(ascending=False).head(8)
print("Top features of the all-feature model:\n", top_full.round(4).to_string())

# ------------------------------------------------------------------ STAGE 8
line("STAGE 8 - Testing with several different test sets")
tests = []
tests.append({"Test": "T1 Stratified hold-out (20%)", "Rows": len(y_te),
              **scores(y_te, pred_rf, proba_rf)})

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
cv_model = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                  n_jobs=-1, random_state=RS)
cvr = cross_validate(cv_model, X_tr, y_tr, cv=cv,
                     scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
                     return_train_score=True)
print("5-fold CV accuracy per fold:", np.round(cvr["test_accuracy"], 4))
print("CV mean train acc %.4f | mean validation acc %.4f | std %.4f"
      % (cvr["train_accuracy"].mean(), cvr["test_accuracy"].mean(), cvr["test_accuracy"].std()))
tests.append({"Test": "T2 5-fold cross-validation", "Rows": len(y_tr),
              "Accuracy": cvr["test_accuracy"].mean(), "Precision": cvr["test_precision"].mean(),
              "Recall": cvr["test_recall"].mean(), "F1": cvr["test_f1"].mean(),
              "ROC AUC": cvr["test_roc_auc"].mean()})

# T3: websites never seen in training (grouped by registered domain)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RS)
g_tr, g_te = next(gss.split(X_url, y, groups=df["reg_domain"]))
Xg = X_url.copy(); Xg["tld_risk"], _, _ = oof_tld_risk(g_tr, g_te)
rf_g = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=2,
                              n_jobs=-1, random_state=RS).fit(Xg.iloc[g_tr][FEATS], y[g_tr])
pg = rf_g.predict_proba(Xg.iloc[g_te][FEATS])[:, 1]
overlap = len(set(df.reg_domain.iloc[g_tr]) & set(df.reg_domain.iloc[g_te]))
print("Unseen-domain test rows:", len(g_te), "| shared domains:", overlap)
tests.append({"Test": "T3 Unseen websites (grouped by domain)", "Rows": len(g_te),
              **scores(y[g_te], (pg >= .5).astype(int), pg)})

# T4: realistic traffic mix where only 10% of URLs are phishing
rng = np.random.RandomState(RS)
leg_i = np.where(y_te == 0)[0]; ph_i = np.where(y_te == 1)[0]
n_ph = int(len(leg_i) / 9)
mix = np.concatenate([leg_i, rng.choice(ph_i, n_ph, replace=False)])
tests.append({"Test": "T4 Real-world mix (10% phishing)", "Rows": len(mix),
              **scores(y_te[mix], pred_rf[mix], proba_rf[mix])})

# T5: noisy copy of test set (5% random jitter on every numeric feature)
noise = X_te * (1 + rng.normal(0, 0.05, X_te.shape))
pn = rf.predict_proba(noise)[:, 1]
tests.append({"Test": "T5 Noisy test data (5% jitter)", "Rows": len(y_te),
              **scores(y_te, (pn >= .5).astype(int), pn)})
test_df = pd.DataFrame(tests)
print("\n" + test_df.round(4).to_string(index=False))
test_df.to_csv(f"outputs/{PRE}test_sets.csv", index=False)

# ------------------------------------------------------------------ STAGE 9
line("STAGE 9 - Fit diagnosis: train vs test, learning and validation curves")
tr_full_pred = rf.predict(X_tr)
print("Random Forest train accuracy %.4f | test accuracy %.4f | gap %.4f"
      % (accuracy_score(y_tr, tr_full_pred), accuracy_score(y_te, pred_rf),
         accuracy_score(y_tr, tr_full_pred) - accuracy_score(y_te, pred_rf)))
sub = rng.choice(len(X_tr), 60000, replace=False)
depths = [2, 4, 6, 8, 12, 16, 20, 30, None]
dlab = [str(d) if d else "none" for d in depths]
vc_tr, vc_te = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=RS).fit(X_tr.iloc[sub], y_tr[sub])
    vc_tr.append(accuracy_score(y_tr[sub], m.predict(X_tr.iloc[sub])))
    vc_te.append(accuracy_score(y_te, m.predict(X_te)))
print("Decision tree depth vs (train, test) accuracy:")
for d, a, b in zip(dlab, vc_tr, vc_te):
    print(f"  depth {d:>4}: train {a:.4f}  test {b:.4f}  gap {a-b:.4f}")
sizes, lc_tr, lc_te = learning_curve(
    RandomForestClassifier(n_estimators=60, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=RS),
    X_tr.iloc[sub], y_tr[sub], train_sizes=[0.05, 0.1, 0.25, 0.5, 0.75, 1.0], cv=3, scoring="accuracy")
print("Learning curve (rows, train, validation):")
for s, a, b in zip(sizes, lc_tr.mean(1), lc_te.mean(1)):
    print(f"  {s:6d}  {a:.4f}  {b:.4f}")

# ------------------------------------------------------------------ STAGE 10
line("STAGE 10 - Threshold choice for the security team")
thr_rows = []
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (proba_rf >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
    thr_rows.append({"Threshold": t, "Precision": precision_score(y_te, p),
                     "Recall": recall_score(y_te, p), "F1": f1_score(y_te, p),
                     "Missed phishing": fn, "False alarms": fp})
thr = pd.DataFrame(thr_rows)
print(thr.round(4).to_string(index=False))
thr.to_csv(f"outputs/{PRE}thresholds.csv", index=False)

imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
print("\nTop 10 features (Random Forest, URL-only):\n", imp.head(10).round(4).to_string())

# single URL latency: feature extraction + prediction, one URL at a time
rf.set_params(n_jobs=1)
sample_urls = df["URL"].iloc[idx_test[:300]].tolist()
t0 = time.perf_counter()
for u in sample_urls:
    xs = pd.DataFrame([extract(u)], columns=FEATURE_NAMES)
    t = normalise(u).split("/")[0].split(":")[0].split(".")[-1]
    xs["tld_risk"] = tld_table.get(t, prior)
    rf.predict_proba(xs[FEATS])
lat = (time.perf_counter() - t0) / len(sample_urls) * 1000
print(f"\nAverage time to check ONE URL (features + prediction): {lat:.1f} ms over {len(sample_urls)} URLs")

joblib.dump({"model": rf, "features": FEATS, "tld_table": tld_table, "prior": prior},
            ("outputs/phish_rf.joblib" if ITER == 2 else "outputs/iter1_phish_rf.joblib"), compress=3)
summary = {"cm": cm.tolist(), "full": full_s, "no_sim": ns_s, "leak": leak,
           "vc": [dlab, vc_tr, vc_te], "lc": [sizes.tolist(), lc_tr.mean(1).tolist(), lc_te.mean(1).tolist()],
           "imp": imp.head(12).to_dict(), "top_full": top_full.to_dict(),
           "cv_folds": cvr["test_accuracy"].tolist(), "latency_ms": lat}
json.dump(summary, open(f"outputs/{PRE}summary.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ FIGURES
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(cm, cmap="Greys")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1], ["Legitimate", "Phishing"]); ax.set_yticks([0, 1], ["Legitimate", "Phishing"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Random Forest confusion matrix (test set)")
fig.tight_layout(); fig.savefig(f"{FIG}confusion_matrix.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot(dlab, vc_tr, "o-", color=DARK, label="Training accuracy")
ax[0].plot(dlab, vc_te, "s--", color=ACCENT, label="Test accuracy")
ax[0].set_xlabel("Decision tree max depth"); ax[0].set_ylabel("Accuracy"); ax[0].legend(frameon=False)
ax[0].set_title("Validation curve (tree depth)")
ax[1].plot(sizes, lc_tr.mean(1), "o-", color=DARK, label="Training accuracy")
ax[1].plot(sizes, lc_te.mean(1), "s--", color=ACCENT, label="Validation accuracy")
ax[1].set_xlabel("Training rows"); ax[1].set_title("Learning curve (Random Forest)"); ax[1].legend(frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{FIG}fit_curves.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for name, ls in [("Random Forest", "-"), ("Decision Tree", "--"), ("Logistic Regression", ":"), ("Naive Bayes", "-.")]:
    p = fitted[name].predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p)
    ax[0].plot(fpr, tpr, ls, color=DARK if name == "Random Forest" else GREY,
               label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
ax[0].plot([0, 1], [0, 1], color="#dddddd"); ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC curves"); ax[0].legend(frameon=False, fontsize=8)
imp.head(10)[::-1].plot.barh(ax=ax[1], color=GREY); ax[1].set_title("Top 10 features (Random Forest)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{FIG}roc_importance.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
df["is_phishing"].map({0: "Legitimate", 1: "Phishing"}).value_counts().plot.bar(ax=ax, color=[GREY, DARK])
ax.set_title("Class balance after cleaning"); ax.set_ylabel("URLs"); ax.tick_params(axis="x", rotation=0)
for p in ax.patches: ax.text(p.get_x() + p.get_width() / 2, p.get_height(), f"{int(p.get_height()):,}", ha="center", va="bottom")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{FIG}class_balance.png", dpi=200); plt.close(fig)
print("\nModel and figures saved.")
