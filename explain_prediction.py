"""Offline, local explanation for the submitted Random Forest. No network calls.
The explanation uses additive changes in node class proportions along tree paths.
This is not SHAP, causal evidence, or proof that a URL is safe.
"""
import argparse
import os
import numpy as np


def contributions(forest, row):
    row = np.asarray(row, dtype=np.float32).reshape(1, -1)
    j = list(forest.classes_).index(1)
    effects = np.zeros(row.shape[1], dtype=float)
    baseline = 0.0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        def prob(node):
            counts = tree.value[node, 0]
            return float(counts[j] / counts.sum())
        node = 0
        baseline += prob(node)
        while tree.children_left[node] != tree.children_right[node]:
            feature = tree.feature[node]
            child = (tree.children_left[node] if row[0, feature] <= tree.threshold[node]
                     else tree.children_right[node])
            effects[feature] += prob(child) - prob(node)
            node = child
    return baseline / len(forest.estimators_), effects / len(forest.estimators_)


def self_test():
    from sklearn.ensemble import RandomForestClassifier
    x = np.array([[0,0],[0,1],[1,0],[1,1],[2,0],[2,1]])
    y = np.array([0,0,0,1,1,1])
    forest = RandomForestClassifier(n_estimators=12, random_state=42).fit(x,y)
    for row in x:
        base, effects = contributions(forest, row)
        expected = forest.predict_proba(row.reshape(1,-1))[0,1]
        assert np.isclose(base + effects.sum(), expected, atol=1e-9)
    print('6/6 explanation reconstruction checks passed (synthetic data).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('url', nargs='?', default='https://example.com')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    from safe_predict import validate_url
    try:
        canonical = validate_url(a.url)
    except ValueError as exc:
        p.error(str(exc))
    os.environ['ITER'] = '2'
    from predict_url import model, feats, tld_table, prior, extract, FEATURE_NAMES, normalise, check
    import pandas as pd
    x = pd.DataFrame([extract(canonical)], columns=FEATURE_NAMES)
    tld = normalise(canonical).split('/')[0].split(':')[0].split('.')[-1]
    x['tld_risk'] = tld_table.get(tld, prior)
    base, effects = contributions(model, x[feats].to_numpy()[0])
    score = float(check([canonical])[0])
    reconstructed = base + effects.sum()
    assert np.isclose(reconstructed, score, atol=1e-8), 'Explanation reconstruction mismatch'
    print('Local model explanation (tree-path decomposition, not SHAP).')
    print(f'Input: {a.url}')
    print(f'Model risk score: {score:.6f}')
    print(f'Reconstructed risk score: {reconstructed:.6f}')
    print('Reconstruction check: PASS')
    print(f'Features with nonzero local contribution: {np.count_nonzero(np.abs(effects)>1e-12)}')
    print('Local explanation summary (aggregate contribution, not causal):')
    print(f'  Baseline: {base:.6f}')
    print(f'  Net adjustment across features: {effects.sum():+.6f}')
    print('Largest local feature influences (not causal):')
    for i in np.argsort(-np.abs(effects))[:3]:
        if abs(effects[i]) > 1e-12:
            print(f'  {feats[i]}: {"raises" if effects[i] > 0 else "lowers"} this prediction relative to baseline')
    print('A hostname-only model cannot verify page safety or explain page content.')
    print('No websites opened. Original model and files unchanged.')

if __name__ == '__main__':
    main()
