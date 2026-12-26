"""Supplementary aggregate subgroup evaluation on the historical dataset.
Reproduces the existing grouped experiment without tuning or saving models.
Run from project_run. Does not modify original files or visit any URL.
Requires tldextract (bundled Public Suffix List, no remote fetching).
"""
from pathlib import Path
import hashlib
import ipaddress
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, log_loss)

EXPECTED = '8e7e0331987e0f4dee0ca29df3b04e1913c19f2d60802c9a929c3e02aed2ff9a'
SEED = 42

def scores(y, p, t):
    pred = p >= t
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
                auc=roc_auc_score(y,p))

def show(name, values):
    print(name + ': ' + ' | '.join(f'{k}={v:.4f}' for k,v in values.items()), flush=True)

def logits(p):
    p = np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def reliability(y,p):
    bins = np.minimum((p*10).astype(int),9)
    ece = 0.0
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += mask.mean()*abs(y[mask].mean()-p[mask].mean())
    return dict(brier=brier_score_loss(y,p), log_loss=log_loss(y,p,labels=[0,1]), ece_10_bins=ece)

def split_groups(y,groups):
    idx=np.arange(len(y))
    def divide(rows,size,seed):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=size,random_state=seed).split(rows,y[rows],groups[rows]))
        return rows[a],rows[b]
    rest,test=divide(idx,.20,SEED)
    fit,other=divide(rest,.25,SEED+1)
    cal,val=divide(other,.50,SEED+2)
    parts={'fit':fit,'calibration':cal,'validation':val,'test':test}
    for name,rows in parts.items():
        if len(np.unique(y[rows]))!=2:
            raise ValueError(f'{name} split lacks a class; cannot evaluate this split.')
    for a,b in combinations(parts.values(),2):
        assert not (set(groups[a]) & set(groups[b])), 'Group overlap detected'
    assert sum(map(len,parts.values()))==len(y)
    return parts

def select_threshold(y,p):
    candidates=[]
    for i in range(5,96):
        t=i/100; pred=p>=t
        precision=precision_score(y,pred,zero_division=0)
        recall=recall_score(y,pred,zero_division=0)
        if precision>=.90: candidates.append((recall,precision,t))
    return max(candidates)[2] if candidates else .5, bool(candidates)

def self_test():
    groups=np.repeat(np.arange(100),4)
    y=np.tile([0,1,0,1],100)
    parts=split_groups(y,groups)
    p=np.where(y==1,.9,.1)
    assert abs(reliability(y,p)['brier']-.01)<1e-8
    assert abs(reliability(y,p)['ece_10_bins']-.1)<1e-8
    t,ok=select_threshold(y,p)
    assert ok and scores(y,p,t)['recall']==1
    model=LogisticRegression().fit(logits(p),y)
    assert model.predict_proba(logits(p)).shape==(400,2)
    print('Synthetic group split, reliability, threshold and calibration checks passed.')

def main():
    import tldextract
    from url_features import host_of
    raw=Path('../data/PhiUSIIL.csv').read_bytes()
    if hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()!=EXPECTED:
        raise SystemExit('Dataset checksum mismatch; stopping.')
    print('Dataset checksum: MATCH',flush=True)
    print('tldextract:',tldextract.__version__,flush=True)
    # Use only ICANN suffixes so tenants on the same privately managed service
    # stay together under the same parent registered domain. This is conservative.
    ext=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=False)
    def group(host):
        host=host.rstrip('.').lower()
        if not host: return None
        try: return 'ip:'+str(ipaddress.ip_address(host))
        except ValueError: pass
        result=ext(host)
        if not result.domain or not result.suffix: return None
        return result.domain+'.'+result.suffix
    assert group('www.example.co.uk')=='example.co.uk'
    assert group('a.example.co.uk')==group('b.example.co.uk')
    assert group('192.0.2.1')=='ip:192.0.2.1'
    print('Offline suffix grouping checks: PASS',flush=True)
    df=pd.read_csv('../data/PhiUSIIL.csv',encoding='utf-8-sig',usecols=['URL','label']).drop_duplicates('URL').reset_index(drop=True)
    print('Preparing registered-domain groups...',flush=True)
    hosts=df.URL.map(host_of)
    groups=hosts.map(group)
    keep=groups.notna()
    print('Excluded rows with unrecognised suffix or no valid group:',int((~keep).sum()),flush=True)
    hosts=hosts[keep].reset_index(drop=True)
    y=(1-df.loc[keep,'label']).to_numpy()
    groups=groups[keep].to_numpy()
    assert set(np.unique(y))=={0,1}
    parts=split_groups(y,groups)
    for name,rows in parts.items():
        print(f'{name}: rows={len(rows)} | groups={len(set(groups[rows]))} | positive share={y[rows].mean():.4f}',flush=True)
    print('Pairwise group overlap: 0 across all four subsets',flush=True)
    fit,cal,val,test=(parts[n] for n in ('fit','calibration','validation','test'))
    print('Fitting n-gram vocabulary and model on fit subset only...',flush=True)
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=300000,sublinear_tf=True)
    model=LogisticRegression(C=4,max_iter=3000,solver='liblinear',random_state=SEED)
    model.fit(vec.fit_transform(hosts.iloc[fit]),y[fit])
    def predict(rows): return model.predict_proba(vec.transform(hosts.iloc[rows]))[:,1]
    pc=predict(cal)
    calibration=LogisticRegression(C=1,solver='lbfgs',random_state=SEED).fit(logits(pc),y[cal])
    def calibrated(p): return calibration.predict_proba(logits(p))[:,1]
    pv=calibrated(predict(val))
    t,eligible=select_threshold(y[val],pv)
    print(f'Validation-selected calibrated threshold: {t:.2f}; precision target feasible: {eligible}',flush=True)
    show('Validation at selected threshold',scores(y[val],pv,t))
    # Test is evaluated only after fitting/calibration/threshold selection.
    rawp=predict(test); p=calibrated(rawp); truth=y[test]
    show('Grouped test uncalibrated at 0.50',scores(truth,rawp,.5))
    show('Grouped test calibrated at selected threshold',scores(truth,p,t))
    show('Grouped test reliability before calibration',reliability(truth,rawp))
    show('Grouped test reliability after calibration',reliability(truth,p))
    print('Calibration bins: count | mean score | observed positive share',flush=True)
    bins=np.minimum((p*10).astype(int),9)
    for b in range(10):
        m=bins==b
        if m.any(): print(f'{b/10:.1f}-{(b+1)/10:.1f}: {m.sum()} | {p[m].mean():.4f} | {truth[m].mean():.4f}',flush=True)
    # Predefined aggregate categories; no individual URLs or scores are printed.
    print('Aggregate grouped-test subgroup evaluation (fixed threshold; no tuning)',flush=True)
    test_groups=groups[test]
    unique, counts=np.unique(test_groups,return_counts=True)
    counts_by_group=dict(zip(unique,counts))
    sizes=np.array([counts_by_group[g] for g in test_groups])
    categories={'single record per test domain':sizes==1,
                'multiple records per test domain':sizes>1}
    for name,mask in categories.items():
        a=truth[mask]; q=p[mask]; pred=q>=t
        n=len(a); pos=int(a.sum()); neg=n-pos
        tp=int(np.sum((a==1)&pred)); fp=int(np.sum((a==0)&pred))
        tn=int(np.sum((a==0)&~pred)); fn=int(np.sum((a==1)&~pred))
        print(f'{name}: n={n} | domains={len(set(test_groups[mask]))} | positives={pos} | negatives={neg}',flush=True)
        print(f'  TP={tp} | FP={fp} | TN={tn} | FN={fn}',flush=True)
        if n and pos and neg:
            show('  metrics',scores(a,q,t))
        else:
            print('  Metrics omitted: both classes are needed for meaningful comparison.',flush=True)
    print('Subgroups reflect domain representation in this historical dataset, not real-world prevalence. No causal conclusions.',flush=True)
    r=scores(truth,p,t)
    print('Both targets met on grouped test:',r['precision']>=.9 and r['recall']>=.8,flush=True)
    print('Scope: group-disjoint supplementary model on previously studied historical data; not external or temporal validation.',flush=True)
    print('Original model and files unchanged. No URLs opened.',flush=True)

if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv: self_test()
    else: main()
