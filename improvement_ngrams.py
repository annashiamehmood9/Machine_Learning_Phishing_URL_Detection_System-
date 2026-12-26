"""Second iteration experiment: character n-grams of the cleaned URL + Logistic Regression"""
import time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from url_features import host_of
df = pd.read_csv("../data/PhiUSIIL.csv", encoding="utf-8-sig").drop_duplicates(subset="URL").reset_index(drop=True)
y = (1 - df["label"]).values
text = df["URL"].map(host_of)
i_tr, i_te = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y, random_state=42)
t0 = time.perf_counter()
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=300000, sublinear_tf=True)
X_tr = vec.fit_transform(text.iloc[i_tr]); X_te = vec.transform(text.iloc[i_te])
clf = LogisticRegression(C=4, max_iter=3000, solver="liblinear").fit(X_tr, y[i_tr])
p = clf.predict_proba(X_te)[:, 1]; pred = (p >= .5).astype(int)
print("Char n-gram TF-IDF of the host name + Logistic Regression (same 80/20 split)")
print("Vocabulary size:", X_tr.shape[1], "| fit time %.1fs" % (time.perf_counter() - t0))
print("Train acc %.4f" % accuracy_score(y[i_tr], clf.predict(X_tr)))
for k, f in [("Accuracy", accuracy_score), ("Precision", precision_score), ("Recall", recall_score), ("F1", f1_score)]:
    print(f"{k:9s} {f(y[i_te], pred):.4f}")
print("ROC AUC   %.4f" % roc_auc_score(y[i_te], p))
