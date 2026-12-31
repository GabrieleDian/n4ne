"""k = 2 cells of dimension 8 with kinematic support at any n (combinatorial list), and the rank of the rational ones. usage: n p points"""
import sys,itertools,time,numpy as np
from cells_k2 import *
def cells2(n):
    """k=2, dim 8, supported: s nonzero columns, g=12-s cyclic classes of size <= s-5"""
    out=[]
    for s in range(6,n+1):
        g=12-s
        if g<2: continue
        for cols in itertools.combinations(range(n),s):
            for cut in itertools.combinations(range(s),g):
                sz=[(cut[(i+1)%g]-cut[i])%s or s for i in range(g)]
                if max(sz)>s-5: continue
                cl=[[cols[(cut[i]+q)%s] for q in range(sz[i])] for i in range(g)]
                f=[a for a in range(n)]
                for i,c in enumerate(cl):
                    for a,b in zip(c,c[1:]): f[a]=a+(b-a)%n
                    a=c[-1]; t=cl[(i+2)%g][0] if g>2 else c[0]
                    # last of class i: rank 2 span first needs class i+1; c_a in span(a+1..f(a)): first column of class i+2
                    f[a]=a+((t-a)%n or n)
                out.append(tuple(f))
    return out
def chunk(a):
    n,p,seed,N,fs=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U); W=rng.integers(1,p,size=(n-4,2,N)).astype(U)
    D=dual(v,z); o=[]; four=0; idx=[]
    for f in fs:
        r=solve2(v,f,D)
        if r is None: four+=1; continue
        if isinstance(r,str) or not r: raise RuntimeError((f,r))
        s,C=residue(v,f,r[0],z); o.append(s*v.pw(v.det(v.matmul(C[:,4:],W)),4)%v.p)
    return np.array(o,U),four
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); N=int(sys.argv[3]); t0=time.time(); fs=cells2(n)
    assert len(set(fs))==len(fs) and all(cell_dim(f)==8 for f in fs)
    if n<=8: assert set(fs)>={f for f,_,_ in inv2(V(p),np.random.default_rng(1).integers(1,p,size=(n,4,2)).astype(U))[0]}
    with Pool(7) as po: R=po.map(chunk,[(n,p,50+i,N//7+1,fs) for i in range(7)],chunksize=1)
    A=np.concatenate([a for a,_ in R],1); print(n,"cells",len(fs),"rational",len(A),"four-mass",R[0][1],"points",A.shape[1],"rank",gr.rank(A,p),f"{time.time()-t0:.0f}s",flush=True)
