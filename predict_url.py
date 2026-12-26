"""
predict_url.py - the end-user tool
Usage:  python predict_url.py                 (runs the built-in test URLs)
        python predict_url.py "some-url.com"  (checks one or more URLs you type)
        THRESHOLD=0.4 python predict_url.py   (changes the decision threshold, default 0.5)
        On Windows:  set THRESHOLD=0.4  then  python predict_url.py
"""
import sys
import time
import joblib
import pandas as pd
import os
ITER = int(os.environ.get("ITER", "2"))
if ITER == 1:
    from url_features import extract, FEATURE_NAMES, normalise
else:
    from url_features import extract_host as extract, HOST_FEATURE_NAMES as FEATURE_NAMES, normalise

MODEL_FILE = "outputs/phish_rf.joblib" if ITER == 2 else "outputs/iter1_phish_rf.joblib"
bundle = joblib.load(MODEL_FILE)
model, feats, tld_table, prior = bundle["model"], bundle["features"], bundle["tld_table"], bundle["prior"]
model.set_params(n_jobs=1)
print(f"Loaded saved model {MODEL_FILE}: {type(model).__name__} with {len(model.estimators_)} trees and {len(feats)} features")
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))   # risk score at or above this = PHISHING

def check(urls):
    X = pd.DataFrame([extract(u) for u in urls], columns=FEATURE_NAMES)
    tlds = [normalise(u).split("/")[0].split(":")[0].split(".")[-1] for u in urls]
    X["tld_risk"] = [tld_table.get(t, prior) for t in tlds]
    risk = model.predict_proba(X[feats])[:, 1]
    return risk

TEST_URLS = [
    # (url, what a human analyst would say)
    ("https://www.google.com/search?q=machine+learning", "legitimate"),
    ("https://en.wikipedia.org/wiki/Phishing", "legitimate"),
    ("https://www.daraz.pk/smartphones/", "legitimate"),
    ("https://www.bbc.co.uk/news/technology", "legitimate"),
    ("https://github.com/scikit-learn/scikit-learn", "legitimate"),
    ("https://www.hbl.com/personal/cards", "legitimate"),
    ("http://paypal-account-verify.secure-login-update.xyz/webscr?cmd=login", "phishing"),
    ("http://192.168.45.10/bank/login.php?user=confirm", "phishing"),
    ("https://meezan-bank-online-unlock.firebaseapp.com/verify", "phishing"),
    ("http://free-bonus-easypaisa-lucky-draw.top/claim?id=88231", "phishing"),
    ("http://appleid.apple.com.account-locked.gq/signin", "phishing"),
    ("http://secure01-hbl-billing.web.app/update/password", "phishing"),
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cases = [(u, "?") for u in sys.argv[1:]]
    else:
        cases = TEST_URLS
    t0 = time.perf_counter()
    risk = [check([u])[0] for u, _ in cases]          # one URL at a time, like real use
    per_url = (time.perf_counter() - t0) / len(cases) * 1000
    if THRESHOLD != 0.5:
        print(f"Decision threshold set to {THRESHOLD:.2f} (default 0.50)")
    print(f"{'URL':72s} {'Risk':>6s}  {'Verdict':10s}  Expected")
    print("-" * 104)
    right = 0
    for (u, exp), r in zip(cases, risk):
        verdict = "PHISHING" if r >= THRESHOLD else "safe"
        ok = (verdict == "PHISHING") == (exp == "phishing")
        right += ok if exp != "?" else 0
        print(f"{u[:72]:72s} {r:6.2f}  {verdict:10s}  {exp}")
    print("-" * 104)
    if cases is TEST_URLS:
        g = sum(((r >= THRESHOLD) == False) for (u, e), r in zip(cases, risk) if e == "legitimate")
        p = sum((r >= THRESHOLD) for (u, e), r in zip(cases, risk) if e == "phishing")
        print(f"Correct on {right} of {len(cases)} hand-made test URLs "
              f"(genuine {g} of 6, phishing {p} of 6)")
    print(f"Average time per URL: {per_url:.1f} ms")
