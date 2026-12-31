"""k = 3 Yangian invariants at n = 10 by gluing: in the BCFW formula
    [j, j+1, n-1, n, 1] Y_L(1..j, I) Y_R(I, j+1..n-1, nhat),   I = (j j+1) cap (n-1 n 1),  nhat = (n n-1) cap (j j+1 1),
Y_L and Y_R may be any invariants, not only terms of the amplitude. This gives C and s explicitly, without solving C z = 0.
usage: procs   (coverage of the supported cells listed in cells10_3.pkl, written by support.py)"""
import sys, time, pickle, itertools
from cells_k2 import *
from count_k2 import cells2
from extra10 import CELL_A, CELL_B, cell_A, cell_B, minors2, trace_terms
from vec import det0
def br4(v,z,a,b,c,d): return det0(np.stack([z[a],z[b],z[c],z[d]]),v.pi)
def subinvariants(v,z,k,only=None):
    """[(cell, s (N), C (k,m,N))] for the m twistors z (m,4,N), k <= 2: all rational ones, or the listed cells."""
    m,_,N=z.shape
    if k==0: return [(None,np.ones(N,U),np.zeros((0,m,N),U))]
    if k>m-4: return []
    out=[]
    if k==1:
        for f in (only or [tuple(c) for c in itertools.combinations(range(m),5)]):
            c=f; w=[det0(np.stack([z[c[q]] for q in range(5) if q!=i]),v.pi) for i in range(5)]; C=np.zeros((1,m,N),U); s=np.ones(N,U)
            for i in range(5): C[0,c[i]]=v.neg(w[i]) if i%2 else w[i]; s=s*w[i]%v.p
            out.append((c,v.inv(s),C))
        return out
    if m==6:                                                         # the top form: C = ker z
        D=dual(v,z); s=np.ones(N,U)
        for i in range(6): s=s*det0(D[:,sorted((i+q)%6 for q in range(2))],v.pi)%v.p
        return [("top",v.inv(s*v.pw(det0(z[:4],v.pi),2)%v.p),D)]
    D=dual(v,z)
    for f in (only or CELLS2[m]):
        X=solve2(v,f,D)
        if X is None: continue
        s,C=residue(v,f,X[0],z); out.append((f,s,C))
    return out
CELLS2={}
def init():
    for m in (7,8,9): CELLS2[m]=cells2(m)
def factor(v,z,j):
    """The bracket and the two sets of shifted twistors, with their expansions in the original ones: s0, row0, (zL, cL), (zR, cR); j 1-based."""
    n,_,N=z.shape; e=np.zeros((n,n,N),U)
    for i in range(n): e[i,i]=1
    a=[j-1,j,n-2,n-1,0]; b=[br4(v,z,*[a[(i+q)%5] for q in (1,2,3,4)]) for i in range(5)]; s=np.ones(N,U); row=np.zeros((n,N),U)
    for i in range(5): s=s*b[i]%v.p; row[a[i]]=b[i]
    cap=lambda x,y,c,d,f: (br4(v,z,y,c,d,f),v.neg(br4(v,z,x,c,d,f)))
    u,w=cap(j-1,j,n-2,n-1,0); I=(z[j-1]*u+z[j]*w)%v.p; cI=(e[j-1]*u+e[j]*w)%v.p
    u,w=cap(n-1,n-2,j-1,j,0); H=(z[n-1]*u+z[n-2]*w)%v.p; cH=(e[n-1]*u+e[n-2]*w)%v.p
    return v.inv(s),row,(np.concatenate([z[:j],I[None]]),np.concatenate([e[:j],cI[None]])),(np.concatenate([I[None],z[j:n-1],H[None]]),np.concatenate([cI[None],e[j:n-1],cH[None]]))
def glued(v,z,j,kL,kR,L=None,R=None,want=None):
    """[(label, s, C)] for the pairs of all rational sub-invariants, or for the listed ones."""
    s0,r0,(zl,cl),(zr,cr)=factor(v,z,j); A=[(f,s,v.matmul(C,cl)) for f,s,C in subinvariants(v,zl,kL,L)]; B=[(f,s,v.matmul(C,cr)) for f,s,C in subinvariants(v,zr,kR,R)]
    return [((j,kL,kR,fa,fb),s0*sa%v.p*sb%v.p,np.concatenate([r0[None],a,b])) for fa,sa,a in A for fb,sb,b in B if want is None or (j,kL,kR,fa,fb) in want]
def rot(f,t=1):
    n=len(f)
    for _ in range(t): f=tuple(x+1 for x in ((f[-1]-n,)+f[:-1]))
    return f
def parity(f):
    """The parity image of a cell, up to a rotation."""
    m=len(f); inv={(x%m):a-(x-x%m) for a,x in enumerate(f)}; return tuple(inv[i]+m-4 for i in range(m))
def insert(f,c):
    """The cell with a zero column inserted at position c."""
    m=len(f); up=lambda x: (x%m)+(x%m>=c)+(x//m)*(m+1); g=[None]*(m+1); g[c]=c
    for a in range(m): g[a+(a>=c)]=up(f[a])
    return tuple(g)
def table():
    """{cell: recipe} for the rational k = 3 cells at n = 10: ("g", label, reflection, rotation), ("z", 9-point k = 2 cell, position) or
    ("a", rotation) for the orbit extra10.CELL_A. The other 30 rational cells do not enlarge the span."""
    first,_=pickle.load(open("glue10_3.pkl","rb")); T={f:("g",)+x for f,x in first.items()}; init(); v=V(2147483647); z=np.random.default_rng(1).integers(1,v.pi,size=(9,4,1)).astype(U); D=dual(v,z)
    for f in CELLS2[9]:
        if solve2(v,f,D) is None: continue
        for c in range(10): T.setdefault(insert(parity(f),c),("z",f,c))
    for t in range(10): assert rot(CELL_A,t) not in T; T[rot(CELL_A,t)]=("a",t)
    return T
def evaluate(v,z,T,fs,full=False):
    """[(s, X)] with C = X D for the listed k = 3 cells at n = 10, from their recipes."""
    n,_,N=z.shape; out={}; todo={}
    if not CELLS2: init()
    for f in fs: r=T[f]; todo.setdefault(r if r[0]=="a" else ("z",r[2]) if r[0]=="z" else ("g",)+r[1][:3]+r[2:],[]).append(f)
    for key,l in todo.items():
        if key[0]=="a": s,C=cell_A(v,np.roll(z,-key[1],0)); out[l[0]]=(s,np.roll(C,key[1],1)); continue
        if key[0]=="z":
            c=key[1]; ix=[i for i in range(n) if i!=c]
            for f,(g,s,X) in zip(l,inv3(v,z[ix],[T[f][1] for f in l],full=True)): C=np.zeros((3,n,N),U); C[:,ix]=X; assert insert(g,c)==f; out[f]=(s,C)
            continue
        _,j,kL,kR,refl,t=key; zr=np.roll(z,-t,0); zr=zr[::-1] if refl else zr                      # the cell was found at rotation 0 and moved by t
        sub=lambda q: None if q[0] in (None,"top") else list(q)
        La=list(dict.fromkeys(T[f][1][3] for f in l)); Lb=list(dict.fromkeys(T[f][1][4] for f in l)); want={T[f][1]:f for f in l}
        for lab,s,C in glued(v,zr,j,kL,kR,sub(La),sub(Lb),want):
            C=C[:,::-1] if refl else C; out[want[lab]]=(s,np.roll(C,t,1))
    return [(out[f][0],out[f][1] if full else out[f][1][:,4:]) for f in fs]
def task(a):
    j,kL,kR,refl=a; init(); n=10; p=2147483647; v=V(p); z=np.random.default_rng(4).integers(1,p,size=(n,4,1)).astype(U)
    if refl: z=z[::-1]
    out=[]
    for lab,s,C in glued(v,z,j,kL,kR):
        if refl: C=C[:,::-1]
        f=perm_of_matrix([[int(x) for x in r] for r in C[:,:,0]],n,p)
        if cell_dim(f)!=4*3 or k_of(f)!=3: out.append((None,lab,refl)); continue
        z0=z[::-1] if refl else z; s1,_C=residue(v,f,C,z0)            # the same invariant up to sign: s det(C ..)^4, C up to GL(3)
        M=v.det(C[:,[q for q in PIV(v,_C)]]); r=s*v.pw(M,4)%v.p*v.inv(s1*v.pw(v.det(_C[:,PIV(v,_C)]),4)%v.p)%v.p
        out.append((f,lab,refl,int(r[0]) if r[0]==1 else int(r[0])-p))
    return out
def PIV(v,C): return v.rref(C)[1]
if __name__=="__main__":
    t0=time.time(); n=10; J=[(j,kL,2-kL,r) for j in range(2,n-2) for kL in range(3) for r in (0,1) if kL<=max(0,j+1-4) and 2-kL<=max(0,n-j+1-4)]
    with Pool(int(sys.argv[1])) as po: R=[x for q in po.map(task,J,chunksize=1) for x in q]
    from collections import Counter
    print("glued",len(R),"degenerate",sum(x[0] is None for x in R),"ratio to the residue of the cell",Counter(x[3] for x in R if x[0]))
    first={}
    for x in R:
        if x[0]:
            f=x[0]
            for t in range(n): first.setdefault(rot(f,t),(x[1],x[2],t))
    S=set(pickle.load(open("cells10_3.pkl","rb"))); G=set(first); print("cells reached with rotations and reflection",len(G),"of the",len(S),"supported; outside the list",len(G-S),f"{time.time()-t0:.0f}s")
    miss=S-G; print("missing by number of zero columns",sorted(Counter(sum(f[a]==a for a in range(n)) for f in miss).items())); pickle.dump((first,miss),open("glue10_3.pkl","wb"))
