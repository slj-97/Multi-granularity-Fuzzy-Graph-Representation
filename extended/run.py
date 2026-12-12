"""Run and independently audit the extended IJFIS experiments. No network access."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from fractions import Fraction
from pathlib import Path
import sys, csv, hashlib, json, platform
import numpy as np
import sklearn, scipy
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, fowlkes_mallows_score
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
# Git checkout: extended/ sits inside the repository. In the submission
# archive, extended/ and code/ are siblings.
BASE=HERE.parent
if not (BASE/'mgfgr.py').is_file():
    BASE=BASE/'code'
sys.path.insert(0,str(BASE))
from mgfgr import gaussian_similarity,max_min_closure,select_lambdas,mgfgr_fusion,evaluate_clustering
from run_section5_2 import load_dermatology
from mgfgr import decode_reciprocal

METRICS=['ARI','NMI','FMI','ACC']
POWERS=[0,.5,1,1.5,2]
def datasets():
    yield 'Dermatology',load_dermatology()[:2]
    for name,loader in [('Iris',load_iris),('Wine',load_wine),('WDBC',load_breast_cancer)]:
        yield name,loader(return_X_y=True)

def ranks(A,b):
    """Label bands by counting adjacent gaps above 2b, including a zero anchor."""
    x=np.append(A.ravel(),0.)
    order=np.argsort(x)
    groups=np.r_[0,np.cumsum(np.diff(x[order])>2*b)]
    out=np.empty_like(groups)
    out[order]=groups
    return out[:-1].reshape(A.shape)

def rule_success(obs, bound, expected):
    # Only the scorer sees the reference layers.
    try:
        decoded = list(decode_reciprocal(obs, bound))
    except ValueError:
        return False
    return len(decoded) == len(expected) and all(
        np.array_equal(x, y) for x, y in zip(decoded, expected)
    )


def checks(S,E,ls,layers,V,trial_seed):
    n=len(S)
    blocks=[]
    L=np.zeros_like(V,dtype=int)
    for cut,t in zip(layers,ls):
        m,g=connected_components(S>=t,directed=False)
        assert np.array_equal(g[:,None]==g,cut)
        blocks.append(int(m))
        L+=cut.astype(int)
    assert all(a<b for a,b in zip(blocks,blocks[1:]))
    ws=1/np.asarray(blocks,dtype=float)
    np.testing.assert_array_equal(np.cumsum(ws),np.unique(V[V>0]))
    assert np.array_equal(np.searchsorted(np.cumsum(ws),V,side='right'),L)
    # Audit the stored observations against the mathematical levels. Only
    # the scorer uses the true partitions. Extrema suffice for each level.
    levels = [Fraction(0)]
    for q in blocks:
        levels.append(levels[-1] + Fraction(1, q))

    def check_bound(obs, b):
        for i, value in enumerate(levels):
            entries = obs[L == i]
            if entries.size:
                assert Fraction(float(entries.min())) >= value - Fraction(b)
                assert Fraction(float(entries.max())) <= value + Fraction(b)

    # A common bound for binary64 encoding alone, verified on every dataset.
    encoding_bound = 1e-12
    check_bound(V, encoding_bound)
    assert encoding_bound < min(ws)/2
    assert rule_success(V, encoding_bound, layers)
    hits={}
    trials={}
    delta=float(ws.min())
    rng=np.random.default_rng(trial_seed)
    for ratio in [.24,.49,.51]:
        key=str(ratio)
        b=ratio*delta
        mid=(np.r_[0,np.cumsum(ws)[:-1]]+np.cumsum(ws))/2
        trials[key]=[]
        for _ in range(20):
            err=np.triu(rng.uniform(-b,b,V.shape))
            obs=V+err+np.triu(err,1).T
            check_bound(obs, b)
            trials[key].append([
                int(np.array_equal(np.searchsorted(mid,obs,side='right'),L)),
                int(np.array_equal(ranks(obs,b),L)),
                int(rule_success(obs,b,layers))
            ])
        hits[key]=np.sum(trials[key],axis=0).tolist()
    assert hits['0.24']==[20,20,20]
    assert hits['0.49'][0]==hits['0.49'][2]==20
    return dict(counts=blocks,thresholds=ls.tolist(),pairs=n*(n-1)//2,
                exact_layers=len(blocks),minimum_weight=delta,encoding_bound=encoding_bound,
                noise_seed=trial_seed,decoder_order=["known","gap","reciprocal_rule"],
                successes=hits,trial_successes=trials)

def independent(y,z):
    tab=np.zeros((len(np.unique(y)),len(np.unique(y))),int)
    np.add.at(tab,(y,z),1)
    acc=tab[linear_sum_assignment(-tab)].sum()/len(y)
    return np.array([adjusted_rand_score(y,z),normalized_mutual_info_score(y,z),
                     fowlkes_mallows_score(y,z),acc])

def run(audit=False):
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    meta=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
              scipy=scipy.__version__,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (Path(__file__),BASE/'mgfgr.py',BASE/'run_section5_2.py')},data={})
    if audit:
        stored=np.load(out/'labels.npz')
        saved=json.loads((out/'summary.json').read_text())
        records=iter(csv.DictReader((out/'runs.csv').open(encoding='utf8')))
        assert meta['sha256']==saved['sha256']
    labels={}
    rows=[]
    for ix,(name,(raw,y)) in enumerate(datasets()):
        X=MinMaxScaler().fit_transform(raw)
        C=len(np.unique(y))
        S=gaussian_similarity(X,n_neighbors=7)
        E=max_min_closure(S)
        ls=select_lambdas(E,max_layers=15)
        cuts=[(E>=l).astype(float) for l in ls]
        V=mgfgr_fusion(E,ls)
        report=checks(S,E,ls,cuts,V,3900+ix)
        counts=report['counts']
        report.update(n=len(y),features=X.shape[1],classes=C,
             xy_sha256=hashlib.sha256(X.astype('<f8').tobytes()+y.astype('<i8').tobytes()).hexdigest())
        variants={'Raw':X,'Closure':E}
        variants.update({f'L{i+1}':A for i,A in enumerate(cuts)})
        for alpha in POWERS:
            M=sum(A/(m**alpha) for A,m in zip(cuts,counts))
            if alpha==1:
                np.testing.assert_allclose(M,V,rtol=0,atol=1e-14)
                M=V
            levels=np.unique(M[M>0])
            assert len(levels)==len(cuts)
            assert all(np.array_equal(M>=s,A) for s,A in zip(levels,cuts))
            variants[f'p{alpha}']=M
        summary={}
        for variant,A in variants.items():
            for starts in [1,10]:
                key=f'{name}_{variant}_{starts}'
                vals=[]
                zs=[]
                for seed in range(50):
                    if audit:
                        z=stored[key][seed]
                        row=next(records)
                        assert [row[x] for x in ['dataset','variant','starts','seed']]==[name,variant,str(starts),str(seed)]
                        v=independent(y,z)
                        np.testing.assert_allclose(v,[float(row[m]) for m in METRICS],rtol=0,atol=1e-14)
                    else:
                        z=KMeans(n_clusters=C,n_init=starts,random_state=seed).fit_predict(A)
                        metrics=evaluate_clustering(y,z)
                        v=[metrics[m] for m in METRICS]
                    zs.append(z)
                    vals.append(v)
                    rows.append([name,variant,starts,seed,*v])
                labels[key]=np.asarray(zs,dtype=np.int16)
                group=summary.setdefault(variant,{})
                group[str(starts)]={stat:dict(zip(METRICS,values)) for stat,values in
                   [('mean',np.mean(vals,axis=0)),('sd',np.std(vals,axis=0,ddof=1))]}
                if audit:
                    ref=saved['data'][name]['variants'][variant][str(starts)]
                    for stat,score in group[str(starts)].items():
                        np.testing.assert_allclose(list(score.values()),[ref[stat][k] for k in METRICS],rtol=0,atol=1e-14)
        if name=='Dermatology':
            old=json.loads((BASE/'results/ablation.json').read_text())
            for k,kold in [('L1','Single-coarse'),('L5','Single-medium'),('L9','Single-fine'),('p1','MG-FGR'),('p0','Equal-weight'),('Closure','Closure rows')]:
                np.testing.assert_array_equal(labels[f'{name}_{k}_1'],[r['labels'] for r in old[kold]['runs']])
        if audit:
            assert report=={k:v for k,v in saved['data'][name].items() if k!='variants'}
        report['variants']=summary
        meta['data'][name]=report
        print(name,counts,report['successes'],len(rows),'runs so far',flush=True)
    if audit:
        assert next(records,None) is None and set(stored.files)==set(labels)
        print('Verified all saved predictions, metrics, summaries, decoding tests and inputs')
    else:
        np.savez_compressed(out/'labels.npz',**labels)
        (out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
        with (out/'runs.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['dataset','variant','starts','seed',*METRICS])
            w.writerows(rows)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run('--verify' in sys.argv)
