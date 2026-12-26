"""Supplementary validation audit, without modifying the original model or reports.
Run from the original project directory, with the original dataset in ../data.
Only aggregate results are printed; no URLs are opened or transmitted.
"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from url_features import extract_host, HOST_FEATURE_NAMES, normalise

RS = 42
EXPECTED = '8e7e0331987e0f4dee0ca29df3b04e1913c19f2d60802c9a929c3e02aed2ff9a'

def main():
    path = Path('../data/PhiUSIIL.csv')
    raw = path.read_bytes()
    actual = hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()
    print('Normalised dataset SHA-256:', actual, flush=True)
    if actual != EXPECTED and hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise SystemExit('Checksum differs from the submitted run log; stop and verify the dataset.')
    print('Dataset checksum: MATCH', flush=True)
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates(subset='URL').reset_index(drop=True)
    y = (1 - df['label']).to_numpy()
    print('Cleaned rows:', len(df), flush=True)
    print('Preparing original host-only features...', flush=True)
    X = pd.DataFrame([extract_host(u) for u in df['URL']], columns=HOST_FEATURE_NAMES)
    tlds = pd.Series([normalise(u).split('/')[0].split(':')[0].split('.')[-1] for u in df['URL']])
    labels = pd.Series(y)
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=RS)
    def mapping(rows):
        prior = float(labels.iloc[rows].mean())
        a = pd.DataFrame({'tld': tlds.iloc[rows].to_numpy(), 'y': y[rows]})
        stats = a.groupby('tld')['y'].agg(['sum','count'])
        return (stats['sum'] + 20*prior)/(stats['count'] + 20), prior
    def encode(rows, table, prior):
        return tlds.iloc[rows].map(table).fillna(prior).to_numpy()
    def prepare(fit_rows, eval_rows):
        # Inner cross-fitting gives every training row an encoding excluding its own label.
        # The outer validation labels are never used in any encoder for that fold.
        oof = np.zeros(len(fit_rows), dtype=float)
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
        for a,b in inner.split(fit_rows, y[fit_rows]):
            table, prior = mapping(fit_rows[a])
            oof[b] = encode(fit_rows[b], table, prior)
        table, prior = mapping(fit_rows)
        fit_x = X.iloc[fit_rows].copy(); fit_x['tld_risk'] = oof
        eval_x = X.iloc[eval_rows].copy(); eval_x['tld_risk'] = encode(eval_rows, table, prior)
        return fit_x, eval_x
    def model():
        return RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=RS)
    def metrics(truth, probs, threshold):
        p = (probs >= threshold).astype(int)
        return {'accuracy':accuracy_score(truth,p),'precision':precision_score(truth,p,zero_division=0),'recall':recall_score(truth,p,zero_division=0),'f1':f1_score(truth,p,zero_division=0),'auc':roc_auc_score(truth,probs)}
    def show(name, result):
        print(name + ': ' + ' | '.join(f'{k}={v:.4f}' for k,v in result.items()), flush=True)
    print('Five-fold validation: encoding fitted within each fold; 100 trees per model.', flush=True)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    preds = np.zeros(len(train))
    results = []
    for i,(a,b) in enumerate(outer.split(train,y[train]),1):
        fit, val = train[a], train[b]
        xfit, xval = prepare(fit,val)
        m = model().fit(xfit,y[fit]); pp = m.predict_proba(xval)[:,1]
        preds[b] = pp
        r=metrics(y[val],pp,.5); results.append(r); show(f'Fold {i}/5',r)
        del m,xfit,xval
    mean = pd.DataFrame(results).mean().to_dict()
    show('Mean corrected CV (threshold 0.50)',mean)
    # Select threshold solely from training-fold out-of-fold predictions.
    choices = [(float(t),metrics(y[train],preds,float(t))) for t in np.arange(.05,.951,.05)]
    feasible = [(t,r) for t,r in choices if r['precision'] >= .90]
    both = [(t,r) for t,r in feasible if r['recall'] >= .80]
    print('OOF validation meets both targets:', bool(both), flush=True)
    if feasible:
        threshold, chosen = max(feasible,key=lambda item:(item[1]['recall'],item[1]['precision']))
        print(f'Validation-selected threshold: {threshold:.2f} (highest recall with precision >= 0.90 on grid)',flush=True)
    else:
        threshold, chosen = .5, metrics(y[train],preds,.5)
        print('No grid threshold reaches validation precision target; keeping 0.50.',flush=True)
    show('OOF validation at selected threshold',chosen)
    print('Fitting supplemental model on the original training split...',flush=True)
    xfit, xtest = prepare(train,test)
    m = model().fit(xfit,y[train]); pp = m.predict_proba(xtest)[:,1]
    base = metrics(y[test],pp,.5); selected = metrics(y[test],pp,threshold)
    show('Existing hold-out at 0.50',base); show('Existing hold-out at validation-selected threshold',selected)
    print('Hold-out meets both targets:', selected['precision']>=.90 and selected['recall']>=.80,flush=True)
    print('Scope: previously used hold-out, not an independent new external dataset.',flush=True)
    print('Original model, dataset and report outputs were not modified.',flush=True)

if __name__ == '__main__':
    main()
