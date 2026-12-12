"""Verify saved labels, statistics and provenance without repeating clustering."""
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, fowlkes_mallows_score
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix
from run_section5_2 import load_dermatology, fuzzy_cmeans
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from mgfgr import run_mgfgr_pipeline

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
METRICS = ['ARI', 'NMI', 'FMI', 'ACC']


def load(name):
    return json.loads((RESULTS / (name + '.json')).read_text(encoding='utf-8'))


def main():
    raw, y, *_ = load_dermatology()
    X = MinMaxScaler().fit_transform(raw)
    count = 0

    def verify_run(run):
        nonlocal count
        labels = np.asarray(run['labels'])
        assert labels.shape == y.shape
        cm = confusion_matrix(y, labels)
        rows, cols = linear_sum_assignment(-cm)
        values = [adjusted_rand_score(y, labels), normalized_mutual_info_score(y, labels),
                  fowlkes_mallows_score(y, labels), cm[rows, cols].sum() / cm.sum()]
        for metric, value in zip(METRICS, values):
            np.testing.assert_allclose(value, run[metric], rtol=0, atol=1e-14)
        count += 1

    def verify_summary(runs, mean, std):
        for run in runs:
            verify_run(run)
        for metric in METRICS:
            a = np.array([r[metric] for r in runs])
            np.testing.assert_allclose(a.mean(), mean[metric], rtol=0, atol=1e-14)
            np.testing.assert_allclose(a.std(ddof=1) if len(a)>1 else 0,
                                       std[metric], rtol=0, atol=1e-14)

    env = load('environment')
    for path, expected in env['sha256'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    for pool in env['threadpools']:
        assert pool['num_threads'] == 1

    comparison = load('comparison')['Dermatology']
    for result in comparison.values():
        verify_summary(result['runs'], result['metrics_mean'], result['metrics_std'])
    for result in load('ablation').values():
        verify_summary(result['runs'], result['mean'], result['std'])
    r = load('robustness')
    assert len(r['draws']) == 100
    for draw in r['draws']:
        for run in draw['methods'].values():
            verify_run(run)
    for method, curves in r['curves'].items():
        for i, eps in enumerate(r['epsilons']):
            vals = np.array([d['methods'][method]['ARI'] for d in r['draws'] if d['epsilon']==eps])
            assert len(vals) == 20
            np.testing.assert_allclose(vals.mean(), curves['mean'][i], atol=1e-14, rtol=0)
            np.testing.assert_allclose(vals.std(ddof=1), curves['std'][i], atol=1e-14, rtol=0)
    s = load('sensitivity')
    for i, k in enumerate(s['ks']):
        runs = s['runs'][str(k)]
        assert [r['seed'] for r in runs] == list(range(50))
        for run in runs:
            verify_run(run)
        for metric in ['ARI','NMI']:
            vals=np.array([r[metric] for r in runs])
            np.testing.assert_allclose(vals.mean(), s[metric.lower()+'_mean'][i], atol=1e-14, rtol=0)
            np.testing.assert_allclose(vals.std(ddof=1), s[metric.lower()+'_std'][i], atol=1e-14, rtol=0)
    ranking = sorted(comparison, key=lambda m:comparison[m]['metrics_mean']['NMI'], reverse=True)
    assert ranking.index('MG-FGR') + 1 == 5
    layers = load('layerwise')
    assert layers['blocks'] == [24,27,39,57,83,120,174,252,365]
    assert count == 1403
    with threadpool_limits(limits=1):
        for run in comparison['FCM']['runs']:
            pred = fuzzy_cmeans(X, 6, random_state=run['seed'])
            np.testing.assert_array_equal(pred, run['labels'])
        pipe = run_mgfgr_pipeline(X, y)
    values = np.unique(pipe['V'][pipe['V'] > 0])
    assert len(values) == len(layers['lambdas']) == 9
    assert load('selected_layers')['single_layers'] == pipe['single_layers']
    np.testing.assert_array_equal(layers['lambdas'], pipe['lambdas'])
    for idx, (threshold, cutoff) in enumerate(zip(layers['lambdas'], values)):
        n, blocks = connected_components(pipe['S'] >= threshold, directed=False)
        assert n == layers['blocks'][idx]
        np.testing.assert_array_equal(blocks[:,None] == blocks[None,:], pipe['V'] >= cutoff)
        np.testing.assert_allclose(adjusted_rand_score(y, blocks), layers['ARI'][idx], atol=1e-14, rtol=0)
    ranking2 = sorted(load('ablation').items(), key=lambda item:-item[1]['mean']['NMI'])
    assert ranking2[1][0] == 'MG-FGR'
    report = {'verified_label_vectors': count, 'metrics_per_vector':4,
              'verified_FCM_runs':len(comparison['FCM']['runs']),
              'recovered_layers':len(values), 'representation_NMI_rank':2,
              'NMI_rank':5, 'input_and_code_hashes_match':True,
              'summary_statistics_match':True}
    (RESULTS/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
