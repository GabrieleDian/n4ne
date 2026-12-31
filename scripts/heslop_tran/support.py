"""Positroid cells of dimension 4k with kinematic support, for any k: at a random point of the cell, with z random in ker C, the 4k tangent
directions must move C z transversally (rank 4k). No equation is solved. usage: n k procs [out.pkl]"""
import sys, time, pickle, collections, itertools
from multiprocessing import Pool
from cells import *
def supported(f,v,rng):
    n=len(f); k=k_of(f); br,col=bridges(f); C=np.zeros((k,n,1),U); d=np.zeros((len(br),k,n,1),U)
    for i,c in enumerate(col): C[i,c]=1
    for t in range(len(br)-1,-1,-1):
        a,b,_=br[t]; al=U(int(rng.integers(1,v.pi)))
        d[:,:,b]=v.add(d[:,:,b],d[:,:,a]*al%v.p); d[t,:,b]=v.add(d[t,:,b],C[:,a]); C[:,b]=v.add(C[:,b],C[:,a]*al%v.p)
    K=v.null(C); z=v.matmul(rng.integers(1,v.pi,size=(4,n-k,1)).astype(U),K).transpose(1,0,2)
    return v.rank(np.concatenate([v.matmul(d[t],z).reshape(1,4*k,1) for t in range(len(br))]))==4*k
def part(a):
    """The cells whose permutation starts with w0: (number of cells of dimension 4k, the supported ones)."""
    n,k,w0=a; out=[]; tot=0; v=V(2147483647); rng=np.random.default_rng(w0)
    for u in itertools.permutations([x for x in range(n) if x!=w0]):
        w=(w0,)+u; base=[w[a] if w[a]>a else w[a]+n for a in range(n)]; s0=sum(base[a]-a for a in range(n))//n; fx=[a for a in range(n) if w[a]==a]
        if not s0-len(fx)<=k<=s0: continue
        for low in itertools.combinations(fx,s0-k):
            f=list(base)
            for q in low: f[q]=q
            f=tuple(f)
            if cell_dim(f)==4*k: tot+=1; out+=[f] if supported(f,v,rng) else []
    return tot,out
if __name__=="__main__":
    n,k,procs=map(int,sys.argv[1:4]); t0=time.time()
    with Pool(procs) as po: R=po.map(part,[(n,k,i) for i in range(n)],chunksize=1)
    S=[f for _,o in R for f in o]
    print(f"n={n} k={k}: cells of dimension {4*k}: {sum(a for a,_ in R)}, supported {len(S)}, by number of zero columns",sorted(collections.Counter(sum(f[a]==a for a in range(n)) for f in S).items()),f"{time.time()-t0:.0f}s")
    if len(sys.argv)>4: pickle.dump(S,open(sys.argv[4],"wb"))
