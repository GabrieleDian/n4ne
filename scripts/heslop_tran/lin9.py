"""Linearised extraction at n = 9: unknown variations of A_1..A_4 with A_0, A_5 given; the products are taken with the BCFW amplitudes."""
import sys, time, pickle, os
from cells_k2 import *
from pairs import minors, pair
from n4ne.field import GF
from n4ne.bcfw import originals, amplitude
n=9
def base(a):
    k,p=a; v=V(p); rng=np.random.default_rng(3); N={1:110,2:560,3:560,4:110}[k]; z=rng.integers(1,p,size=(n,4,N)).astype(U)
    kb=min(k,5-k); I=inv2(v,z)[0] if kb==2 else None
    W=rng.integers(1,p,size=(5,k,N)).astype(U)
    if k==2: J=I
    elif k==3: J=inv3(v,z,[f for f,_,_ in I])
    else: J=[(f,t[0][0],t[0][1]) for f,t in invariants(v,z,k,cells(n,k,4*k))[0]]
    A=np.array([s*v.pw(v.det(v.matmul(X,W)),4)%v.p for _,s,X in J],U); q=gr.ech(A.T,p)[1]
    return k,([I[i][0] for i in q] if k==3 else [J[i][0] for i in q]),len(J)      # k=3 labelled by the k=2 cell it is dual to
def chunk(a):
    """An accidental zero mod p (about 1 in 2^31 per entry) makes a batch of points special: replace it by a fresh one."""
    p,seed,N,B=a
    for q in range(5):
        try: return chunk0((p,seed+10**6*q,N,B))
        except ZeroDivisionError: print("batch",seed,"replaced",flush=True)
    raise RuntimeError("five special batches: not accidental")
def chunk0(a):
    p,seed,N,B=a; v=V(p); F=GF(p); z=np.random.default_rng(seed).integers(1,p,size=(n,4,N)).astype(U); D=dual(v,z); Y={}
    for k in (1,4): Y[k]=[t[0] for _,t in invariants(v,z,k,B[k])[0]]
    Y[2]=[(s,X) for _,s,X in inv2(v,z,B[2])[0]]; Y[3]=[(s,X) for _,s,X in inv3(v,z,B[3])]
    amp=[originals([[F(int(z[i,m,q])) for m in range(4)] for i in range(n)],F) for q in range(N)]; out=[]
    for k in (1,2,3,4):
        T=[amplitude(t,5-k,F) for t in amp]
        C=np.array([[[[x.v for x in r[4:]] for r in c] for _,c in t] for t in T],U).transpose(1,2,3,0); s=np.array([[x.v for x,_ in t] for t in T],U).T
        A=minors(p,C,s); Q=minors(p,np.array([X for _,X in Y[k]],U),np.array([sy for sy,_ in Y[k]],U)); out.append(pair(p,Q,A,5).sum(1)%v.p)
    return np.concatenate(out).T
if __name__=="__main__":
    p=int(sys.argv[1]); procs=int(sys.argv[2]); t0=time.time(); fn=f"basis9_{p}.pkl"
    with Pool(procs) as po:
        if os.path.exists(fn): B=pickle.load(open(fn,"rb"))
        else:
            r=po.map(base,[(k,p) for k in (1,2,3,4)],chunksize=1); B={k:b for k,b,_ in r}; print("cells",{k:c for k,_,c in r},"independent",{k:len(b) for k,b,_ in r},f"{time.time()-t0:.0f}s",flush=True); pickle.dump(B,open(fn,"wb"))
        tot=sum(map(len,B.values())); ch=20; R=np.concatenate(po.map(chunk,[(p,500+i,ch,B) for i in range(-(-(tot+60)//ch))],chunksize=1))
    print("n=9: unknowns",tot,"points",len(R),"rank",gr.rank(R,p),"control: rank with",tot-20,"points",gr.rank(R[:tot-20],p),f"{time.time()-t0:.0f}s",flush=True)
    off=np.cumsum([0]+[len(B[k]) for k in (1,2,3,4)]); print("ranks by sector",[gr.rank(R[:,off[i]:off[i+1]],p) for i in range(4)],"A1+A4",gr.rank(R[:,np.r_[off[0]:off[1],off[3]:off[4]]],p),"A2+A3",gr.rank(R[:,off[1]:off[3]],p))
