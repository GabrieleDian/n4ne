"""n = 9 trees: complete bases (k = 2 cells solved in ker z; k = 3 by parity) and the linearised extraction problem."""
import sys, time, itertools, numpy as np
from multiprocessing import Pool
from cells import *
from cells import dual
import modrank as gr
from n4ne.positroid import perm_of_matrix
def groups(f):
    """k = 2 cell: loops, and the parallel classes (cyclic intervals) of the nonzero columns."""
    n=len(f); L=[a for a in range(n) if f[a]==a]; rest=[a for a in range(n) if a not in L]; g=[]
    par=lambda a,b: interval_rank(f,a,(b-a)%n+1)==1
    st=[i for i,a in enumerate(rest) if not par(rest[i-1],a)]
    for x,i in enumerate(st):
        j=st[(x+1)%len(st)]; m=(j-i)%len(rest) or len(rest); g.append([rest[(i+q)%len(rest)] for q in range(m)])
    return L,g
def solve2(v,f,D,rawX=False):
    """C z = 0 on a k = 2 cell with n = 9: C = X D, X a 2-plane in F^5 killed by D_loops, meeting ker(D_g) for every class g.
    Returns X-spaces (rows), [] without support; four-mass boxes are left out (rational sums, dependent at n = 8)."""
    L,g=groups(f); m=D.shape[0]; N=D.shape[2]; col=lambda I: D[:,list(I)].transpose(1,0,2)
    S=v.null(col(L)) if L else np.stack([np.stack([np.full(N,int(i==j),U) for j in range(m)]) for i in range(m)])   # allowed vectors
    if S.shape[0]<2: return []
    if S.shape[0]==2: return [S if rawX else v.matmul(S,D)]
    d=S.shape[0]; K=[]
    for q in g:
        if len(q)<2: continue
        Q=v.matmul(np.concatenate([col(q)]),S.transpose(1,0,2)); k=v.null(Q)                                        # in S coordinates
        if k.shape[0]==0: return []
        if k.shape[0]<d-1: K.append(k)
    K.sort(key=lambda k:k.shape[0]); pts=[k for k in K if k.shape[0]==1]
    if len(pts)>2: return []
    if len(pts)==2: Xs=np.concatenate(pts)
    elif len(pts)==1:
        # line through P meeting the others: span(P,k_i) intersected
        o=[np.concatenate([pts[0],k]) for k in K[1:]]
        if any(v.rank(x)<x.shape[0] for x in o): return []
        Xs=meet(v,o) if o else None
    elif d==3: return "?"                                                                                            # cannot occur
    else:
        ln=[k for k in K if k.shape[0]==2]
        if d==4 and len(K)==4 and len(ln)==4: return None                                                            # four-mass box
        if d==5 and len(K)==3 and len(ln)==3:                                                                        # transversal of three lines in P^4
            H=meet(v,[np.concatenate([ln[0],ln[1]]),ln[2]]) ; P=H
            if P.shape[0]!=1: return "?"
            Xs=meet(v,[np.concatenate([P,ln[0]]),np.concatenate([P,ln[1]])])
        elif d==4 and len(ln)==len(K)==2: return "?"
        else: return "?"
    if Xs is None or Xs.shape[0]!=2: return []
    Xs=v.matmul(Xs,S); return [Xs if rawX else v.matmul(Xs,D)]
def inv2(v,z,fs=None):
    n=z.shape[0]; D=dual(v,z); out=[]; un=0; four=0
    for f in (fs or cells(n,2,8)):
        r=solve2(v,f,D)
        if r is None: four+=1; continue
        if isinstance(r,str): un+=1; print("unhandled",groups(f)); continue
        if not r: continue
        try: s,C0=residue(v,f,r[0],z)
        except (RuntimeError,ZeroDivisionError):
            if fs: raise                                                         # a given basis must stay complete
            continue
        out.append((f,s,C0[:,n-(n-4):]))
    if not fs and (un,len(out),four)!=(0,)+{6:(1,0),7:(21,0),8:(176,2),9:(942,18)}[n]:   # the classification of the paper
        raise RuntimeError(f"incomplete list of cells: {len(out)} rational, {four} four-mass, {un} unhandled")
    return out,un,four
def dualD(v,D):
    """Dbar_i in ker z: the covector killing the m-1 columns D_{i+1}..D_{i+m-1}."""
    m,n,N=D.shape; return np.stack([v.null(D[:,[(i+q)%n for q in range(1,m)]].transpose(1,0,2))[0] for i in range(n)],1)
def inv3(v,z,fs,full=False):
    """k = n-4-2 invariants by parity: C = the annihilator, inside ker z, of the k = 2 solution for the dual columns Dbar."""
    n=z.shape[0]; D=dual(v,z); Db=dualD(v,D); out=[]
    for f in fs:
        C=v.matmul(v.null(solve2(v,f,Db,True)[0]),D); g=perm_of_matrix([[int(C[i,j,0]) for j in range(n)] for i in range(C.shape[0])],n,v.pi)
        if cell_dim(g)!=4*C.shape[0]: raise RuntimeError(f"{f} -> {g} has dimension {cell_dim(g)}")
        inv={(x%n):a-(x-x%n) for a,x in enumerate(f)}                                     # parity: g(i) = f^-1(i) + n - 4
        if g!=tuple(inv[i]+n-4 for i in range(n)): raise RuntimeError(f"{f} -> {g} is not the parity image")
        s,C0=residue(v,g,C,z); out.append((g,s,C0 if full else C0[:,4:]))
    if len({g for g,_,_ in out})!=len(fs): raise RuntimeError("two cells with one parity image")
    return out
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); N=int(sys.argv[3]); v=V(p); rng=np.random.default_rng(3); t0=time.time()
    z=rng.integers(1,p,size=(n,4,N)).astype(U); I,un,four=inv2(v,z)
    W=rng.integers(1,p,size=(n-4,2,N)).astype(U)
    A=np.array([s*v.pw(v.det(v.matmul(X,W)),4)%v.p for _,s,X in I],U)
    from collections import Counter
    F2=[f for f,_,_ in I]; J=inv3(v,z,F2); W3=rng.integers(1,p,size=(n-4,n-6,N)).astype(U); A3=np.array([s*v.pw(v.det(v.matmul(X,W3)),4)%v.p for _,s,X in J],U)
    print("k =",n-6,"by parity: cells",len(J),"distinct",len({g for g,_,_ in J}),"rank",gr.rank(A3,p))
    print(n,"k=2: supported rational cells",len(I),"four-mass",four,"unhandled",un,"rank",gr.rank(A,p),"points",N,"by loops",Counter(sum(f[a]==a for a in range(n)) for f,_,_ in I),f"{time.time()-t0:.0f}s")
