"""Trees at n = 10 from the decagon limit of F^(6), in the cyclic and reflection-symmetric ansatz (as cyc.py at n = 8, 9):
A_k = combination of sums over the 20 rotations and reflections of the rational invariants. The products are independent unknowns.
usage: dims p procs   (writes basis10_{p}.pkl)
       fit p procs [save]   (needs it; also every coefficient of F^(6) changed by 1, as a control)
       bcfw p         (the recovered trees against the BCFW ones at fresh points)
All need glue10_3.pkl (glue.py)."""
import os, sys, time, pickle
from glue import *
n,r=10,6
def parity_invariants(v,z,fs):
    """k = n-4-k' invariants from the k' = 1, 2 cells: C = annihilator, inside ker z, of the k' solution for the dual columns."""
    D=dual(v,z); Db=dualD(v,D); out=[]
    for f in fs:
        if k_of(f)==2: X=solve2(v,f,Db,True)[0]
        else: X=v.null(Db[:,[a for a in range(n) if f[a]==a]].transpose(1,0,2))
        C=v.matmul(v.null(X),D); s,C0=residue(v,parity(f),C,z); out.append((s,C0))
    return out
def cell1(c):
    """The k = 1 cell with nonzero columns c."""
    c=sorted(c); f=list(range(n))
    for a,b in zip(c,c[1:]+[c[0]+n]): f[a]=b
    return tuple(f)
def orbits(fs):
    out=[]; seen=set()
    for f in sorted(fs):
        if f not in seen: out.append(f); seen|={rot(f,t) for t in range(n)}
    return out
def representatives(k,T,p=2147483647):
    """One cell per rotation orbit; k = 4, 5 are labelled by the k = 2, 1 cells they are dual to."""
    if k in (1,5): return orbits([cell1(c) for c in itertools.combinations(range(n),5)])
    if k==3: return orbits(T)
    v=V(p); D=dual(v,np.random.default_rng(1).integers(1,p,size=(n,4,1)).astype(U)); return orbits([f for f in cells2(n) if solve2(v,f,D) is not None])
def plain(v,z,k,fs,T):
    """[(s, C)] at the twistors z."""
    if k==1: return [(s,C) for _,s,C in subinvariants(v,z,1,[tuple(a for a in range(n) if f[a]!=a) for f in fs])]
    if k==2:
        D=dual(v,z); return [residue(v,f,solve2(v,f,D)[0],z) for f in fs]
    if k==3: return [(s,C) for s,C in evaluate(v,z,T,fs,True)]
    return parity_invariants(v,z,fs)
def symmetrised(v,z,k,fs,T,refl=True):
    """For every cell the 20 (or 10) terms (s, X), C = X D(z) in the original labelling."""
    out=[[] for _ in fs]
    for q in ((0,1) if refl else (0,)):
        for t in range(n):
            zr=np.roll(z[::-1] if q else z,-t,0)
            for i,(s,C) in enumerate(plain(v,zr,k,fs,T)): C=np.roll(C,t,1); out[i].append((s,(C[:,::-1] if q else C)[:,4:]))
    return out
def dims(a):
    p,k,refl,seed,N,part=a; v=V(p); T=table(); fs=representatives(k,T)[part]; rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U); W=rng.integers(1,p,size=(6,k,N)).astype(U)
    o=[]
    for l in range(0,len(fs),40): o+=[np.array([s*v.pw(v.det(v.matmul(X,W)),4)%v.p for s,X in x],U).sum(0)%v.p for x in symmetrised(v,z,k,fs[l:l+40],T,refl)]
    return (k,refl,part.start,seed),np.array(o,np.uint32)
if __name__=="__main__" and sys.argv[1]=="dims":
    p,procs=int(sys.argv[2]),int(sys.argv[3]); t0=time.time(); T=table(); M={k:len(representatives(k,T)) for k in range(1,6)}; print("rotation orbits",M,f"{time.time()-t0:.0f}s",flush=True)
    J=[(p,k,rf,s,60,slice(a,a+50)) for k,N in ((3,10),(2,5),(4,5),(1,1),(5,1)) for rf in (True,False) for s in range(N) for a in range(0,M[k],50)]
    with Pool(procs) as po: R=dict(po.map(dims,J,chunksize=1))
    B={}
    for k in range(1,6):
        for rf in (True,False):
            S=sorted({q[3] for q in R if q[:2]==(k,rf)}); A=np.concatenate([np.concatenate([R[q] for q in sorted(R) if q[:2]==(k,rf) and q[3]==s]) for s in S],1); pv=gr.ech(A.T.astype(U),p,False)[1]
            print(f"k={k} {'rotations and reflection' if rf else 'rotations'}: orbits {len(A)}, points {A.shape[1]}, dimension {len(pv)}",f"{time.time()-t0:.0f}s",flush=True)
            if rf: fs=representatives(k,T); B[k]=[fs[i] for i in pv]
    pickle.dump(B,open(f"basis10_{p}.pkl","wb"))

import ctypes
from fractions import Fraction
from pairs import minors
from corr import terms, lhs
from cyc import rational
from n4ne.lightlike import load_fgraphs
def _lib():
    d=os.path.dirname(os.path.abspath(__file__)); so=os.path.join(d,"pairs4.so")
    if not os.path.exists(so):
        import subprocess
        tmp=so+f".{os.getpid()}"; subprocess.check_call(["gcc","-O3","-march=native","-shared","-fPIC",os.path.join(d,"pairs4.c"),"-o",tmp]); os.replace(tmp,so)
    return ctypes.CDLL(so)
def orbit_pairs(p,mA,mB,sym=False):
    """mA, mB: per orbit element (minors (na,m), s, orbit index, number of orbits) at one point; the matrix of orbit products."""
    (A,sa,ga,oa),(B,sb,gb,ob)=mA,mB; out=np.zeros((oa,ob),U); P=lambda x: x.ctypes.data_as(ctypes.c_void_p)
    A,B,sa,sb=[np.ascontiguousarray(x,np.uint32) for x in (A,B,sa,sb)]; ga,gb=[np.ascontiguousarray(x,np.int32) for x in (ga,gb)]; i=ctypes.c_int64
    if LIB.pairs4(i(len(A)),i(len(B)),i(A.shape[1]),P(A),P(B),P(sa),P(sb),P(ga),P(gb),i(oa),i(ob),ctypes.c_uint32(p),P(out),int(sym)): raise ValueError("pairs4")
    return out
def complement(mB,k):
    """The minors of B on the complements of the k-subsets of range(r), with the Laplace sign."""
    idx={S:i for i,S in enumerate(itertools.combinations(range(r),r-k))}; S=list(itertools.combinations(range(r),k)); return [idx[tuple(c for c in range(r) if c not in q)] for q in S],[(sum(q)-k*(k-1)//2)%2 for q in S]
def products(p,z,B,T):
    """(N, number of products): A_1 A_5 (all), A_2 A_4 (all), A_3 A_3 (upper triangle, off-diagonal ones twice); twice the first two."""
    v=V(p); N=z.shape[2]; M={}
    for k in range(1,6):
        o=[]
        for l in range(0,len(B[k]),60): o+=symmetrised(v,z,k,B[k][l:l+60],T)
        g=np.repeat(np.arange(len(o)),[len(x) for x in o]); X=np.array([X for x in o for _,X in x],U); s=np.array([s for x in o for s,_ in x],U); M[k]=(minors(p,X,s)[0],s,g,len(o))
    out=[]
    for q in range(N):
        row=[]
        for k in (1,2,3):
            j,sg=complement(None,k); (a,sa,ga,oa),(b,sb,gb,ob)=M[k],M[r-k]; b=b[:,j,q].copy()
            for c,x in enumerate(sg):
                if x: b[:,c]=v.neg(b[:,c])
            t=orbit_pairs(p,(a[:,:,q],sa[:,q],ga,oa),(b,sb[:,q],gb,ob),k==3)
            if k==3: i,h=np.triu_indices(oa); t=t[i,h]*np.where(i==h,1,2).astype(U)%v.p
            else: t=(t*U(2)%v.p).ravel()
            row.append(t)
        out.append(np.concatenate(row).astype(np.uint32))
    return np.array(out)
def batch(a):
    p,seed,N,B,T,TG=a
    for q in range(4):
        try:
            s=seed+10**6*q; z=np.random.default_rng(s).integers(1,p,size=(n,4,N)).astype(U); y=np.array([lhs((n,p,s,N,t)) for t in TG],np.uint32); return products(p,z,B,T),y.T
        except ZeroDivisionError: print("batch",seed,"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
if __name__=="__main__" and sys.argv[1]!="none": LIB=_lib()
def factors(x,d):
    """The matrices of the products, their ranks, and the vectors (scale of A_1, A_2 and sign and scale of A_3 by convention)."""
    o=0; w={}; info=[]
    for k in (1,2,3):
        a,b=d[k],d[r-k]
        if k==3: M=np.zeros((a,a),U); i,j=np.triu_indices(a); M[i,j]=x[o:o+len(i)]; M[j,i]=M[i,j]; o+=len(i)
        else: M=x[o:o+a*b].reshape(a,b); o+=a*b
        q=[rational(int(t),P0) for t in M.ravel()]; info.append((k,a,b,gr.rank(M,P0),int((M!=0).any(1).sum()),max(abs(t) for t,_ in q),max(t for _,t in q)))
        i,j=[int(t[0]) for t in np.nonzero(M)]; w[k]=M[:,j]
        if k!=3: w[r-k]=M[i]*U(pow(int(M[i,j]),-1,P0))%U(P0)
        else: w["33"]=int(M[j,j])                                    # M = b b^T, w = b b_j: w w^T = M_jj M
    return w,info
if __name__=="__main__" and sys.argv[1]=="fit":
    P0=p=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time(); T=table(); B=pickle.load(open(f"basis10_{p}.pkl","rb")); d={k:len(B[k]) for k in B}; nc=d[1]*d[5]+d[2]*d[4]+d[3]*(d[3]+1)//2
    fg=load_fgraphs(6); import corr; keep=corr.load_fgraphs; TG=[terms(n),[]]
    for e,m,c,*_ in fg: corr.load_fgraphs=lambda L,e=e,m=m: [(e,m,Fraction(1))]; TG.append(terms(n))
    corr.load_fgraphs=keep; assert sum(map(len,TG[2:]))==len(TG[0]); ch=64 if nc>1000 else 16; N=-(-(nc+150)//ch)*ch
    print(f"n=10 p={p}: dimensions {d}, products {nc}, points {N}, terms in the limit {len(TG[0])}, f-graphs {len(fg)}",f"{time.time()-t0:.0f}s",flush=True)
    with Pool(procs) as po: R=po.map(batch,[(p,7000+i,ch,B,T,TG) for i in range(N//ch)],chunksize=1)
    A=np.concatenate([a for a,_ in R]); Y=np.concatenate([y for _,y in R]).astype(U); del R; P=U(p)
    Y=np.concatenate([Y[:,:1],(Y[:,2:]+P-Y[:,1:2])%P],1).astype(np.uint32)                    # y, and its change when one coefficient grows by 1
    if "save" in sys.argv: np.savez(f"fit10_{p}.npz",A=A,Y=Y)
    print(f"evaluated {time.time()-t0:.0f}s",flush=True)
    E,pv=gr.ech(np.concatenate([A,Y],1),p); rk=sum(c<nc for c in pv); span=lambda c: c not in pv and not E[rk:,c].any()
    print("rank of the products",rk,"of",nc,"; correlator in their span:",span(nc),f"{time.time()-t0:.0f}s",flush=True)
    print("still in the span with the coefficient of f-graph g changed by 1:",[span(nc+1+g) for g in range(len(fg))],flush=True)
    if rk==nc and span(nc):
        x=E[:nc,nc]; w,info=factors(x,d); pickle.dump({"x":x,"w":w,"basis":B},open(f"trees10_{p}.pkl","wb"))
        for k,a,b,rr,nz,h1,h2 in info: print(f"A_{k} x A_{r-k}: recovered matrix {a}x{b}, rank {rr}, nonzero rows {nz}, largest numerator/denominator {h1}/{h2}")
if __name__=="__main__" and sys.argv[1]=="bcfw":
    from n4ne.field import GF
    from n4ne.bcfw import originals, amplitude
    P0=p=int(sys.argv[2]); d=pickle.load(open(f"trees10_{p}.pkl","rb")); w,B=d["w"],d["basis"]; v=V(p); F=GF(p); N=4; T=table(); rng=np.random.default_rng(777); z=rng.integers(1,p,size=(n,4,N)).astype(U); res={}
    for k in range(1,6):
        W=rng.integers(1,p,size=(6,k,N)).astype(U); I=[(b,int(c)) for b,c in zip(B[k],w[k]) if c]; S=symmetrised(v,z,k,[b for b,_ in I],T); rec=np.zeros(N,U)
        for x,(_,c) in zip(S,I):
            for s,X in x: rec=(rec+s*v.pw(v.det(v.matmul(X,W)),4)%v.p*U(c))%v.p
        out=[]
        for q in range(N):
            t=0
            for s,C in amplitude(originals([[F(int(z[i,m,q])) for m in range(4)] for i in range(n)],F),k,F):
                X=np.array([[x.v for x in y[4:]] for y in C],U)[:,:,None]; t=(t+s.v*int(v.pw(v.det(v.matmul(X,W[...,[q]])),4)[0]))%p
            out.append(int(rec[q])*pow(t,-1,p)%p)
        res[k]=out[0]; print(f"p={p} A_{k}: {len(I)} orbits; recovered/BCFW at {N} points",[rational(q,p) for q in out],"constant:",len(set(out))==1,flush=True)
    print("products of the ratios (1,5), (2,4):",[rational(res[k]*res[r-k]%p,p) for k in (1,2)],"; (3,3) ratio^2 / M_jj:",rational(res[3]*res[3]*pow(w["33"],-1,p)%p,p))
