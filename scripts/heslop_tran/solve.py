"""Global solution set of sum_k A_k A_{n-4-k} = given: propagation on the exact quadratic system E m = y, y from corr.py.
The BCFW amplitudes (`true`) enter only in printed comparisons and in the linearised rank.
Variables (k,i). A branch is a set of assumptions. Every deduction is an implication over any field containing the coefficients."""
import sys, numpy as np, time
from cells import U
import modrank as gr
n=int(sys.argv[1]); p=int(sys.argv[2]); d=np.load(f"products{n}_{p}.npz"); t=np.load(f"amplitudes{n}_{p}.npz"); r=n-4
E=d["E"].astype(np.int64); piv=d["piv"]; M=d["M"][d["nz"]]
off={}; c=0
for k in range(1,r): off[k]=c; c+=len(t[f"t{k}"])
NV=c; true=np.concatenate([t[f"t{k}"] for k in range(1,r)]); I=off_i=np.array([off[k]+i for k,i,j,_ in M]); J=np.array([off[r-k]+j for k,i,j,_ in M])
y=np.load(f"ycorr{n}_{p}.npy")                              # the data: from the correlator only (corr.py)
def rhs_bcfw():
    """The same vector from the BCFW amplitudes: used only for the comparison in corr.py."""
    return np.array([sum(int(e)*int(true[a]*true[b]) for e,a,b in zip(E[q][w],I[w],J[w]))%p for q in range(len(E)) for w in [np.nonzero(E[q])[0]]])
name=lambda v:[(k,int(v-off[k])) for k in off if v>=off[k]][-1]
def linear(known):
    """Substitute the known variables, eliminate the remaining quadratic monomials; return the RREF of the linear rows, and the
    quadratic system in RREF."""
    kv=np.array([known.get(v,-1) for v in range(NV)],dtype=np.int64); ki=kv[I]; kj=kv[J]
    quad=np.nonzero((ki<0)&(kj<0))[0]; lin=np.zeros((len(E),NV+1),np.int64); lin[:,-1]=y
    A=E%p
    for q in np.nonzero((ki>=0)&(kj>=0))[0]: lin[:,-1]=(lin[:,-1]-A[:,q]*(ki[q]*kj[q]%p))%p
    for q in np.nonzero((ki>=0)&(kj<0))[0]: lin[:,J[q]]=(lin[:,J[q]]+A[:,q]*ki[q])%p
    for q in np.nonzero((ki<0)&(kj>=0))[0]: lin[:,I[q]]=(lin[:,I[q]]+A[:,q]*kj[q])%p
    S=np.concatenate([A[:,quad],lin],1); R,pv=gr.ech(S.astype(U),p); R=R.astype(np.int64); nq=len(quad)
    m=sum(x<nq for x in pv); return R[m:,nq:],[x-nq for x in pv[m:]],R[:m],quad,pv[:m]
def propagate(known,nonzero,log=True):
    known=dict(known); nonzero=set(nonzero)
    for it in range(60):
        L,lp,Q,quad,qp=linear(known); new={}
        if NV in lp: return "contradiction",known,nonzero
        for row,c in zip(L,lp):
            if np.count_nonzero(row[:NV])==1: new[c]=int(row[NV])
        nq=len(quad); mono=0; before=len(nonzero)
        for row,c in zip(Q,qp):
            if np.count_nonzero(row[:nq])==1 and not row[nq:nq+NV].any():
                a,b,val=I[quad[c]],J[quad[c]],int(row[-1]); mono+=1
                if val: nonzero|={a,b}
                elif a in nonzero and b not in new: new[b]=0
                elif b in nonzero and a not in new: new[a]=0
                if val and a==b: pass
        nonzero|={v for v,x in {**known,**new}.items() if x}
        bad=[v for v in new if v in nonzero and new[v]==0]
        if bad: return "contradiction",known,nonzero
        if log: print(f"  step {it}: known {len(known)} + {len(new)}, linear relations {len(lp)}, fixed products {mono}, nonzero {len(nonzero)}",flush=True)
        if not new and len(nonzero)==before: break
        known.update(new)
    return ("solved" if len(known)==NV else "stuck"),known,nonzero
if __name__=="__main__":
    t0=time.time(); print("variables",NV,"equations",len(E),"rank check",gr.rank(E.astype(U),p))
    J1=np.zeros((len(E),NV),np.int64)                       # local statement, complete basis
    for q in range(len(M)):
        J1[:,I[q]]=(J1[:,I[q]]+E[:,q]*int(true[J[q]]))%p; J1[:,J[q]]=(J1[:,J[q]]+E[:,q]*int(true[I[q]]))%p
    print("linearised rank",gr.rank((J1%p).astype(U),p),"of",NV)
    st,kn,nzv=propagate({},set()); print("no assumption:",st,len(kn),"zero:",sum(x==0 for x in kn.values()),"nonzero:",[name(v) for v in sorted(nzv)],[int(true[v]) for v in sorted(nzv)])
    print("wrong deductions",sum((x-int(true[v]))%p!=0 for v,x in kn.items()),f"{time.time()-t0:.0f}s")
