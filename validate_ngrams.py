"""Supplementary character n-gram validation; never opens any URL.
Run from project_run. Does not change the original model or its outputs.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from url_features import host_of

EXPECTED = '8e7e0331987e0f4dee0ca29df3b04e1913c19f2d60802c9a929c3e02aed2ff9a'
RS = 42

def metrics(y, p, t):
    pred = p >= t
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0), auc=roc_auc_score(y,p))

def show(name, r):
    print(name + ': ' + ' | '.join(f'{k}={v:.4f}' for k,v in r.items()), flush=True)

def main():
    path = Path('../data/PhiUSIIL.csv')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
    if digest != EXPECTED:
        raise SystemExit('Dataset checksum mismatch; stop and verify source.')
    print('Dataset checksum: MATCH', flush=True)
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates(subset='URL').reset_index(drop=True)
    y = (1 - df['label']).to_numpy()
    text = df['URL'].map(host_of)
    train, test = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=RS)
    fit, val = train_test_split(train,test_size=.25,stratify=y[train],random_state=RS)
    print(f'Fit: {len(fit)} | Validation: {len(val)} | Existing hold-out: {len(test)}',flush=True)
    print('Fitting TF-IDF vocabulary on fit subset only...',flush=True)
    vec = TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=300000,sublinear_tf=True)
    a = vec.fit_transform(text.iloc[fit]); b=vec.transform(text.iloc[val])
    print('Training Logistic Regression...',flush=True)
    model = LogisticRegression(C=4,max_iter=3000,solver='liblinear',random_state=RS).fit(a,y[fit])
    pv = model.predict_proba(b)[:,1]
    show('Validation at threshold 0.50',metrics(y[val],pv,.5))
    grid = [(i/100, metrics(y[val],pv,i/100)) for i in range(5,96)]
    eligible = [(t,m) for t,m in grid if m['precision'] >= .90]
    if eligible:
        t,m = max(eligible,key=lambda x:(x[1]['recall'],x[1]['precision']))
    else:
        t=.5; m=metrics(y[val],pv,t)
        print('No grid threshold achieved validation precision target; default retained.',flush=True)
    print(f'Validation-selected threshold: {t:.2f}',flush=True)
    show('Validation at selected threshold',m)
    print('Validation meets both targets:',m['recall']>=.8 and m['precision']>=.9,flush=True)
    # Evaluate the same fitted model; do not refit or tune using hold-out labels.
    p = model.predict_proba(vec.transform(text.iloc[test]))[:,1]
    show('Existing hold-out at threshold 0.50',metrics(y[test],p,.5))
    r=metrics(y[test],p,t); show('Existing hold-out at selected threshold',r)
    print('Hold-out meets both targets:',r['recall']>=.8 and r['precision']>=.9,flush=True)
    print('Scope: same historical dataset and hold-out, not independent external verification.',flush=True)
    print('Original model and files were not modified.',flush=True)

if __name__ == '__main__':
    main()
