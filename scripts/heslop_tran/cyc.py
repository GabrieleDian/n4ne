"""Global extraction in the cyclic ansatz: A_k = sum of cyclically summed invariants; products as independent unknowns; data from the
four-point correlator; rank-one test. usage: n p procs"""
import sys, time, os
from cells_k2 import *
from pairs import minors, pair
from corr import terms, lhs
def orbit_sum(v,z,k,reps,which):
    """For each representative the list over rotations t of (s,X) in the original labelling."""
    n=z.shape[0]; out=[[] for _ in reps]
    for t in range(n):
        zr=np.roll(z,-t,0)                                                       # zr_i = z_{i+t}
        if which=="cells": J=[(x[1][0][0],x[1][0][1]) for x in invariants(v,zr,k,reps)[0]]
        elif which=="k2": J=[(s,X) for _,s,X in inv2(v,zr,reps)[0]]
        else: J=[(s,X) for _,s,X in inv3(v,zr,reps)]
        D=dual(v,zr)
        for i,(s,X) in enumerate(J): C=np.roll(v.matmul(X,D),t,1); out[i].append((s,C[:,4:]))
    # X is in the gauge D(z) with the identity in the last n-4 columns, whatever the rotation
    return out
def reps(n,fs):
    seen=set(); out=[]
    for f in fs:
        if f in seen: continue
        o=set(); g=f
        for _ in range(n): g=tuple(x+1 for x in ((g[-1]-n,)+g[:-1])); o.add(g)
        seen|=o; out.append(f)
    return out
def kind(n,k): return "cells" if k in (1,n-5) else ("k2" if k==2 else "k3")
def value(v,O,W):
    return np.array([np.array([s*v.pw(v.det(v.matmul(X,W)),4)%v.p for s,X in o],U).sum(0)%v.p for o in O],U)
def basis1(a):
    n,k,p,N=a; v=V(p); rng=np.random.default_rng(11); z=rng.integers(1,p,size=(n,4,N)).astype(U)
    if kind(n,k)=="cells": fs=[f for f,_ in invariants(v,z[...,:4],k,cells(n,k,4*k))[0]]
    else: fs=[f for f,_,_ in inv2(v,z[...,:4])[0]]
    if n==8 and k==2: fs=[f for f in fs if f not in FOURMASS8]
    R=reps(n,fs); O=orbit_sum(v,z,k,R,kind(n,k)); A=value(v,O,rng.integers(1,p,size=(n-4,k,N)).astype(U))
    return k,[R[i] for i in gr.ech(A.T,p)[1]],len(R)
def chunk0(a):
    n,p,seed,N,B=a; v=V(p); z=np.random.default_rng(seed).integers(1,p,size=(n,4,N)).astype(U); r=n-4; m={}
    for k in B:
        O=orbit_sum(v,z,k,B[k],kind(n,k)); m[k]=minors(p,np.array([X for o in O for _,X in o],U),np.array([s for o in O for s,_ in o],U))
    out=[]
    for k in range(1,r//2+1):
        t=pair(p,m[k],m[r-k],r); a_,b_=len(B[k]),len(B[r-k]); t=(t.reshape(a_,n,b_,n,N).sum((1,3))%v.p)
        if 2*k==r: i,j=np.triu_indices(a_); t=t[i,j]*np.where(i==j,1,2).astype(U)[:,None]%v.p
        else: t=(t*U(2)%v.p).reshape(-1,N)
        out.append(t)
    return np.concatenate(out).T.astype(np.uint32)
def chunk(a):
    n,p,seed,N,B,T=a
    for q in range(4):
        try: s=seed+10**6*q; return chunk0((n,p,s,N,B)),lhs((n,p,s,N,T))
        except ZeroDivisionError: print("batch",seed,"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
def rational(x,p):
    """Smallest a/b = x mod p by the Euclidean algorithm (|a|, b < 2^15)."""
    a,b,u,w=p,x,0,1
    while b*b*2>p: q=a//b; a,b,u,w=b,a-q*b,w,u-q*w
    return (b,w) if w>0 else (-b,-w)
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time(); r=n-4; T=terms(n); ch=16
    with Pool(procs) as po:
        R=po.map(basis1,[(n,k,p,{8:40,9:90}[n]) for k in range(1,r)],chunksize=1); B={k:b for k,b,_ in R}
        d={k:len(B[k]) for k in B}; nc=sum((d[k]*(d[k]+1)//2 if 2*k==r else d[k]*d[r-k]) for k in range(1,r//2+1))
        print(f"n={n} p={p}: orbits",{k:c for k,_,c in R},"cyclic dimensions",d,"products",nc,f"{time.time()-t0:.0f}s",flush=True)
        G=po.map(chunk,[(n,p,9000+i,ch,B,T) for i in range(-(-(nc+60)//ch))],chunksize=1)
    A=np.concatenate([g for g,_ in G]).astype(U); y=np.concatenate([g for _,g in G]); print("points",len(A),f"{time.time()-t0:.0f}s",flush=True)
    np.savez(f"cyc{n}_{p}.npz",A=A.astype(np.uint32),y=y); import pickle; pickle.dump(B,open(f"cycB{n}_{p}.pkl","wb"))
    os.environ["OMP_NUM_THREADS"]="16"; E,pv=gr.ech(np.concatenate([A,y[:,None]],1),p); rk=sum(c<nc for c in pv)
    print("rank of the products",rk,"of",nc,"; correlator in their span:",nc not in pv,f"{time.time()-t0:.0f}s",flush=True)
    if rk==nc and nc not in pv:
        x=E[:nc,-1]; o=0
        for k in range(1,r//2+1):
            a,b=d[k],d[r-k]
            if 2*k==r: M=np.zeros((a,a),U); i,j=np.triu_indices(a); M[i,j]=x[o:o+len(i)]; M[j,i]=x[o:o+len(i)]; o+=len(i)
            else: M=x[o:o+a*b].reshape(a,b); o+=a*b
            q=[rational(int(t),p) for t in M.ravel()]; print(f"A_{k} x A_{r-k}: recovered matrix {a}x{b}, rank",gr.rank(M,p),"largest numerator/denominator",max(abs(s) for s,_ in q),max(t for _,t in q))
