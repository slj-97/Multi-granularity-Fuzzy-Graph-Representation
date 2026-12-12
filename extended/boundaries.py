"""Sharpness examples, graph diagnostics, and a check of the row-distance identity."""
from run import datasets,MinMaxScaler,gaussian_similarity,max_min_closure,select_lambdas
from run import np,threadpool_limits,connected_components,mgfgr_fusion
from scipy.spatial.distance import pdist,squareform

def cut(*g):
    a=np.array(g)
    return (a[:,None]==a).astype(float)

def collision(A,B,radius):
    Y=(A+B)/2
    assert np.max(abs(A-Y))==np.max(abs(B-Y))==radius
    assert not np.array_equal(A,B)

def check():
    P,Q=cut(1,1,2),cut(1,2,2)
    collision(P,Q,.5)
    collision(P/2,Q/2,.25)  # Both partitions have two blocks.
    J,A,B,I=cut(1,1,1,1),cut(1,1,2,2),cut(1,1,2,3),np.eye(4)
    assert np.all(J>=A) and np.all(A>=B) and np.all(B>=I)
    collision(J+A+I,1.5*J+B+I,.25)
    print("Boundary collisions verified for known weights, the reciprocal rule and unrestricted weights.")
    for name,(raw,y) in datasets():
        X=MinMaxScaler().fit_transform(raw)
        S=gaussian_similarity(X)
        n,g=connected_components(S,directed=False)
        sizes=np.bincount(g)
        E=max_min_closure(S)
        ls=select_lambdas(E)
        V=mgfgr_fusion(E,ls)
        prev=0.
        dist=np.zeros_like(E)
        for v,t in zip(np.unique(V[V>0]),ls):
            b=(E>=t).sum(axis=1)
            dist+=(np.maximum(v-V,0)**2-np.maximum(prev-V,0)**2)*(b[:,None]+b[None,:])
            prev=v
        np.testing.assert_allclose(dist,squareform(pdist(V,'sqeuclidean')),atol=1e-11,rtol=1e-11)
        print(name,'components',n,'largest',sizes.max(),'singletons',sum(sizes==1))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
