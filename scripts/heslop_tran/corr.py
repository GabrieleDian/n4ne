"""The data y of the system from the correlator alone: 2 (lim xi F^(n-4) - 1) A_{n,n-4} at many points, with f-graph input,
expanded on the products of invariants; compared with the products of the BCFW amplitudes."""
import sys, time, numpy as np
from multiprocessing import Pool
from products import basis, monos, rows
from cells import *
from n4ne.lightlike import load_fgraphs, labelled_terms
import modrank as gr
def terms(n):
    out=[]
    for e,num,c,*_ in load_fgraphs(n-4):
        for t in labelled_terms(n,e,num)[0]:
            q=dict(t)
            for a in range(n):
                for d in (1,2):
                    b=(a+d)%n; k=(min(a,b),max(a,b)); q[k]=q.get(k,0)+1
            out.append((c,{k:x for k,x in q.items() if x}))
    return out
def lhs(a):
    n,p,seed,N,T=a; v=V(p); z=np.random.default_rng(seed).integers(1,p,size=(n,4,N)).astype(U); P={}
    for _,t in T:
        for (i,j),x in t.items(): P.setdefault((i,j),{})[x]=None
    for (i,j),d in P.items():
        X=v.det(np.stack([z[(i-1)%n],z[i],z[(j-1)%n],z[j]])); iX=v.inv(X)
        for x in d: d[x]=v.pw(X if x>0 else iX,abs(x))
    tot=np.zeros(N,U)
    for c,t in T:
        w=np.full(N,c.numerator%p*pow(c.denominator,-1,p)%p,U)
        for k,x in t.items(): w=w*P[k][x]%v.p
        tot=(tot+w)%v.p
    # A_{n,n-4} = delta(D chi) / prod of consecutive maximal minors of D, up to the Jacobian det(z_1..z_4)^4 (ordered minors)
    D=dual(v,z); s=np.ones(N,U); m=n-4
    for i in range(n): s=s*v.det(D[:,sorted((i+q)%n for q in range(m))])%v.p
    J=v.pw(v.det(z[:4]),m); return (v.sub(tot,np.ones(N,U))*U(2)%v.p)*v.inv(s*J%v.p)%v.p
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time(); d=np.load(f"products{n}_{p}.npz"); nz=d["nz"]; E=d["E"]
    B=basis(n,p); T=terms(n); ch=60; N=len(nz)+200; seeds=[100+i for i in range(-(-N//ch))]
    print(n,p,"f-graph terms in the limit",len(T),flush=True)
    with Pool(procs) as po:
        R=np.concatenate(po.map(rows,[(n,p,s,ch,B) for s in seeds],chunksize=1)); y=np.concatenate(po.map(lhs,[(n,p,s,ch,T) for s in seeds]))
    Rf,pv=gr.ech(np.concatenate([R[:,nz].astype(U),y[:,None]],1),p); assert np.array_equal(Rf[:len(E),:-1],E),"different span"
    print("correlator in the span of the products:",len(nz) not in pv,"rank",len(pv))
    yc=Rf[:,-1].astype(np.int64)
    np.save(f"ycorr{n}_{p}.npy",yc); sys.argv=[sys.argv[0],str(n),str(p)]; import solve as S; yb=S.rhs_bcfw()
    print("data from the correlator = products of BCFW amplitudes:",np.array_equal(yc,yb)," opposite sign:",np.array_equal((p-yc)%p,yb),f"{time.time()-t0:.0f}s")
