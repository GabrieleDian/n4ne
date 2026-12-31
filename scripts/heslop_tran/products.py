"""Products Y1_i*Y_{n-5,j} and Y2_i*Y2_j at n = 8 (n = 7: Y1_i*Y2_j; n = 6: Y1_i*Y1_j), all evaluated at the maximal polygon:
rank and kernel of the linear map (a c^T, b b^T) -> sum_k A_k A_{n-4-k}."""
import sys, time, itertools, os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from multiprocessing import Pool
from cells import *
import modrank as gr
def basis(n,p):
    """Independent rational cells for every k, preferring cells with zero columns (lower-point invariants)."""
    v=V(p); rng=np.random.default_rng(5); N=260; z=rng.integers(1,p,size=(n,4,N)).astype(U); out={}
    for k in range(1,n-4):
        fs=[f for f in cells(n,k,4*k) if f not in FOURMASS8]; fs.sort(key=lambda f:(-sum(f[a]==a for a in range(n)),f))
        I,D=invariants(v,z,k,fs); W=rng.integers(1,p,size=(n-4,k,N)).astype(U)
        A=np.array([t[0][0]*v.pw(v.det(v.matmul(t[0][1],W)),4)%v.p for _,t in I],U)
        out[k]=[I[i][0] for i in gr.ech(A.T,p)[1]]
    return out
def monos(n,B):
    """(k,i,j): the products entering sum_k A_k A_{n-4-k}, i<=j when both factors have the same k; and their multiplicity."""
    r=n-4; M=[]
    for k in range(1,r//2+1):
        for i in range(len(B[k])):
            for j in range(len(B[r-k])):
                if 2*k==r and j<i: continue
                M.append((k,i,j,2 if (2*k!=r or j>i) else 1))
    return M
def rows(a):
    n,p,seed,N,B=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U); r=n-4
    I={k:invariants(v,z,k,B[k])[0] for k in B}
    s={k:np.array([t[0][0] for _,t in I[k]]) for k in B}; X={k:np.array([t[0][1] for _,t in I[k]]) for k in B}   # (cells,k,r,N)
    # Laplace: det(X_i|X_j) = sum_S sign minors_S(X_i) minors_{S^c}(X_j)
    def minors(x,k):
        return np.array([[v.det(x[i][:,list(S)]) for S in itertools.combinations(range(r),k)] for i in range(len(x))],U)
    m={k:minors(X[k],k) for k in B}; out=[]
    for k in range(1,r//2+1):
        S=list(itertools.combinations(range(r),k)); Sc=[tuple(c for c in range(r) if c not in q) for q in S]; idx={q:i for i,q in enumerate(itertools.combinations(range(r),r-k))}
        t=np.zeros((len(B[k]),len(B[r-k]),N),U)
        for a_,q in enumerate(S):
            sg=(sum(q)-k*(k-1)//2)%2; w=m[k][:,a_][:,None]*m[r-k][:,idx[Sc[a_]]][None]%v.p
            t=(t+(v.neg(w) if sg else w))%v.p
        t=v.pw(t,4)*(s[k][:,None]*s[r-k][None]%v.p)%v.p
        if 2*k==r:
            i,j=np.triu_indices(len(B[k])); t=t[i,j]*np.where(i==j,1,2).astype(U)[:,None]%v.p
        else: t=(t*U(2)%v.p).reshape(-1,N)
        out.append(t)
    return np.concatenate(out).T.astype(np.uint32)
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time()
    B=basis(n,p); M=monos(n,B); N=len(M)+120; ch=60
    print(n,p,"basis",{k:len(B[k]) for k in B},"products",len(M),f"{time.time()-t0:.0f}s",flush=True)
    with Pool(procs) as po: R=np.concatenate(po.map(rows,[(n,p,100+i,ch,B) for i in range(-(-N//ch))],chunksize=1))
    nz=np.nonzero(R.any(0))[0]; print("points",len(R),"nonzero products",len(nz),f"{time.time()-t0:.0f}s",flush=True)
    E,piv=gr.ech(R[:,nz].astype(U),p); print("rank",len(piv),"kernel among the nonzero products",len(nz)-len(piv),f"{time.time()-t0:.0f}s",flush=True)
    np.savez(f"products{n}_{p}.npz",E=E.astype(np.uint32),piv=np.array(piv),nz=nz,M=np.array(M),B1=np.array([(k,)+f for k in B for f in B[k]]))
