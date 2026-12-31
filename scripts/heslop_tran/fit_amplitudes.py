import sys, numpy as np
from collections import Counter
from products import basis
from cells import *
from n4ne.field import GF
from n4ne.bcfw import originals, amplitude
import modrank as gr
n=int(sys.argv[1]); p=int(sys.argv[2]); d=np.load(f"products{n}_{p}.npz"); E=d["E"].astype(U); piv=d["piv"]; nz=d["nz"]; M=d["M"]; r=n-4
B=basis(n,p); v=V(p); F=GF(p)
# the true amplitudes in the basis
N=20; rng=np.random.default_rng(77); z=rng.integers(1,p,size=(n,4,N)).astype(U); true={}
for k in B:
    I,D=invariants(v,z,k,B[k]); A=[]; y=[]; nb=len(B[k])
    amp=[amplitude(originals([[F(int(z[i,m,q])) for m in range(4)] for i in range(n)],F),k,F) for q in range(N)]
    for rep in range(-(-(nb+20)//N)):
        W=rng.integers(1,p,size=(r,k,N)).astype(U)
        A.append(np.array([t[0][0]*v.pw(v.det(v.matmul(t[0][1],W)),4)%v.p for _,t in I],U))
        C=np.array([[[[int(x.v) for x in row[4:]] for row in c] for _,c in a] for a in amp],U).transpose(2,3,1,0)   # k,r,terms,N
        s=np.array([[int(x.v) for x,_ in a] for a in amp],U).T; T=s.shape[0]
        CC=C.reshape(k,r,T*N); WW=np.broadcast_to(W[:,:,None],(r,k,T,N)).reshape(r,k,T*N)
        y.append(((s.reshape(-1)*v.pw(v.det(v.matmul(CC,WW)),4)%v.p).reshape(T,N).astype(object).sum(0)%p).astype(U))
    G=np.concatenate([np.concatenate(A,1).T,np.concatenate(y)[:,None]],1); R,pv=gr.ech(G,p)
    assert pv==list(range(nb)); x=[int(t) for t in R[:nb,nb]]; true[k]=[t-p if t>p//2 else t for t in x]
    print(f"A_{n},{k}: coefficients",Counter(true[k]))
Mz=M[nz]; free=[i for i in range(len(nz)) if i not in set(piv.tolist())]
single=[a for a in range(len(piv)) if not E[a,free].any()]
fixed=[tuple(Mz[piv[a]][:3]) for a in single]
print("products",len(M),"zero",len(M)-len(nz),"rank",len(piv),"kernel",len(free),"individually fixed",len(fixed),Counter(f[0] for f in fixed))
val=lambda t:true[t[0]][t[1]]*true[r-t[0]][t[2]]
print("fixed with nonzero value",sum(val(f)!=0 for f in fixed),"involved in the kernel",len(nz)-len(fixed))
sup=[int(np.count_nonzero(E[:,c]))+1 for c in free]; print("kernel vector supports",sorted(Counter(sup).items())[:12])
print("kernel entries",Counter((int(x) if x<p//2 else int(x)-p) for x in E[:,free].ravel() if x).most_common(8))
np.savez(f"amplitudes{n}_{p}.npz",**{f"t{k}":np.array(true[k]) for k in true})
