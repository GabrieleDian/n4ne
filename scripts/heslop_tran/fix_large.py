"""The freedom left in the one-loop amplitudes at n = 9 and 10 by F^(n-3) is fixed by F^(n-2): the method of fix_oneloop.py for the solutions of
oneloop9.py and oneloop10.py.

n = 9: all crossing pairs of boxes. n = 10: the solution is known on one box b of each rotation class. L_k at b + t is the solution at the twistors
rotated by t, so the pairs (representative, any box) are used, and the pairs of (2,3,j,j+1), j = 4..7, with any box: five boxes meet no representative with a
nonzero O. The pentagons are always those of rotation 0. The invariants at the rotated twistors are
brought to one gauge with the k x k minors of the change of basis. Rows and columns of a point are left out where the cut of a four-mass box is not rational.
T_3 at n = 10 is known up to its scale, T_3 T_3 = m A_3 A_3 with m = M_jj of tree10.py, so L_3 L_3 is multiplied by m.
Controls in the same run: every coefficient of F^(n-2) changed by 1.
usage: terms n procs   (the terms of the limit with the poles of a crossing pair; writes terms{n}.npz)
       check n   (after terms, n <= 8: the same terms as twofree.two_point_terms)
       fit n p points procs   (writes fixed{n}_{p}.pkl; needs terms{n}.npz and the files of cuts9.py or cuts10.py)
       compare n p points procs   (L_0 ... L_r against products of four trees)"""
import sys, time, pickle, itertools
import tree10, oneloop10, oneloop9, fourmass10, fix_oneloop, cuts, twofree
from oneloop10 import *
from cuts import *
from twofree import planar, Cut, spinors, OFF
from cells_k2 import inv2, inv3
from cyc import orbit_sum, kind
from n4ne.bcfw import amplitude, originals
from n4ne.lightlike import hamiltonian_cycles, fingerprint
def setup(m):
    global n,r,reps,left,bx,pn,ROT,PAIRS
    n=m; r=n-4; bx=boxes(n); pn=pents(n); fix_oneloop.n=n; fix_oneloop.r=r
    reps=bx if n<10 else [b for b in bx if min(turn(b,t) for t in range(n))==b]; ROT={}
    for t in (range(n) if n==10 else (0,)):
        for b in reps: ROT.setdefault(turn(b,t),(b,t))
    assert len(ROT)==len(bx); ok=lambda b,c: not planar(b,c,n) and not planar(c,b,n)
    left=reps+([turn((0,1,j,j+1),2) for j in (2,3,4,5)] if n==10 else [])
    PAIRS=[(b,c) for i,b in enumerate(left) for c in bx if ok(b,c) and not (c in left and left.index(c)<i)]
def turn(b,t): return tuple(sorted((a+t)%n for a in b))
def graph_terms(a):
    """The labelled terms of one f-graph with the poles of a pair of PAIRS: exponents over the pairs of n+2 points."""
    g,e,num=a; m=n+2; adj=[set() for _ in range(m)]; ix=np.zeros((m,m),int); out=[]
    for i,(x,y) in enumerate(itertools.combinations(range(m),2)): ix[x,y]=ix[y,x]=i
    for u,w in e:
        if (u,w) not in num: adj[u].add(w); adj[w].add(u)
    ed=np.array([(u,w,-1) for u,w in e]+[(u,w,q) for (u,w),q in num.items()]); np_=m*(m-1)//2; total=0
    dih=np.array([[(d*i-st*d)%n for i in range(n)] for st in range(n) for d in (1,-1)])               # position i of the cycle -> label
    P0_,P1_=[np.array([ix[x,n+f] for x in range(n)]) for f in (0,1)]; bit=1<<np.arange(n)
    for q1,q2 in itertools.combinations(range(m),2):
        rest=[x for x in range(m) if x not in (q1,q2)]; at={x:i for i,x in enumerate(rest)}
        for cyc in hamiltonian_cycles(n,[{at[w] for w in adj[x] if w in at} for x in rest]):
            lab=np.empty((4*n,m),int); lab[:,[rest[c] for c in cyc]]=np.concatenate([dih,dih]); lab[:2*n,q1]=n; lab[:2*n,q2]=n+1; lab[2*n:,q1]=n+1; lab[2*n:,q2]=n
            T=np.zeros((4*n,np_),np.int8); np.add.at(T,(np.arange(4*n)[:,None],ix[lab[:,ed[:,0]],lab[:,ed[:,1]]]),ed[:,2].astype(np.int8)[None]); total+=4*n
            T=T[OKM[((T[:,P0_]<0)*bit).sum(1),((T[:,P1_]<0)*bit).sum(1)]]
            if len(T): out.append(T)
    if not out: return g,np.zeros((0,np_),np.int8),total
    T=np.concatenate(out); return g,np.unique(T,axis=0),total
def masks():
    """OKM[m0,m1]: do the sets of poles m0 of l1 and m1 of l2 (bit masks) contain a pair of PAIRS?"""
    M=np.zeros((1<<n,1<<n),bool); up={b:[m for m in range(1<<n) if all(m>>a&1 for a in b)] for b in bx}
    for b,c in PAIRS: M[np.ix_(up[b],up[c])]=True
    return M
def same_graphs(d,fg):
    if "graphs" not in d or str(d["graphs"])!=fingerprint(fg): sys.exit(f"terms{n}.npz was made from other f-graphs, or from the same ones in another order: run `terms` again")
def load_terms(p,fg):
    """TERMS as in twofree.two_point_terms without coefficients, the graph of every term, and the terms of every pair."""
    d=np.load(f"terms{n}.npz"); same_graphs(d,fg); E=d["E"]; g=d["g"]; P={q:i for i,q in enumerate(itertools.combinations(range(n+2),2))}; bit=1<<np.arange(n)
    m0,m1=[((E[:,[P[a,n+f] for a in range(n)]]<0)*bit).sum(1) for f in (0,1)]; key=m0*(1<<n)+m1; o=np.argsort(key,kind="stable"); u,s=np.unique(key[o],return_index=True); s=np.append(s,len(o)); sel={}
    for b,c in PAIRS:
        x,y=sum(1<<a for a in b),sum(1<<a for a in c); h=np.nonzero(((u>>n)&x==x)&(u&y==y))[0]; sel[b,c]=np.sort(np.concatenate([o[s[i]:s[i+1]] for i in h]+[np.zeros(0,int)])).astype(np.int32)
    return ([Fraction(1)]*len(E),E,P),g,sel
def mm(A,B,p):
    """A B mod p < 2^31 with exact doubles."""
    f=lambda x: x.astype(np.float64); s=np.uint64(16); m=U(65535); A=np.asarray(A,U); B=np.asarray(B,U); a0,a1,b0,b1=f(A&m),f(A>>s),f(B&m),f(B>>s); P=U(p); q=lambda x: x.astype(U)%P
    return ((q(a1@b1)*U(65536)%P+q(a1@b0)+q(a0@b1))%P*U(65536)+q(a0@b0))%P
def load(p):
    """The solution SOL {box or pentagon: (coefficients (numerators, 1 + invariants), [(k, element, coefficient)])}, the trees, the scale of L_3 L_3."""
    global SOL,SIZES,INV,TREE,SCALE
    if n==9:
        d=pickle.load(open(f"oneloop9_{p}.pkl","rb")); INV,TREE=d["basis"],d["trees"]; raw={b:(x,[]) for b,x in d["solution"].items()}; SCALE=1
        for m in range(n): b=oneloop9.fourmass_box(m); x=d["solution"][b]; raw[b]=(x[:-2],[(2,m,x[-2]),(3,m,x[-1])])
    else:
        INV=pickle.load(open("basis10_full.pkl","rb")); tree10.P0=p; oneloop10.TT=table(); TREE=trees(p); d=pickle.load(open(f"trees10_{p}.pkl","rb")); w,_=factors(d["x"],{k:len(d["basis"][k]) for k in d["basis"]}); SCALE=w["33"]; raw={}
        for f in ("oneloop10","oneloop10four"):
            for b,(x,el) in pickle.load(open(f"{f}_{p}.pkl","rb"))[1].items(): raw[b]=(x,[(l[1],l,c) for l,c in el])
    SIZES=[1]+[len(INV[k]) for k in range(1,r)]; SOL={b:(np.array(x,dtype=U).reshape(-1,sum(SIZES)),el) for b,(x,el) in raw.items()}; tree10.LIB=tree10._lib()
def invariants_at(v,z):
    """{k: (minors (terms,C(r,k),N), s, group)} at the twistors z (n,4,N), in the gauge of z."""
    if n==10: return {k:values(v,z,k,INV[k],oneloop10.TT) for k in range(1,r)}
    out={}
    for k in range(1,r):
        I=[(s,X) for _,s,X in (inv2(v,z,INV[2])[0] if k==2 else inv3(v,z,INV[3]))] if k in (2,3) else [x[0] for _,x in invariants(v,z,k,INV[k])[0]]
        s=np.array([a for a,_ in I],U); out[k]=(minors(v.pi,np.array([X for _,X in I],U),s)[0],s,np.arange(len(I)))
    return out
def tree_at(v,z,k):
    """(minors, s) of the terms of the tree T_k."""
    o=symmetrised(v,z,k,TREE[k][0],oneloop10.TT) if n==10 else orbit_sum(v,z,k,TREE[k][0],kind(n,k)); s=np.array([a*U(c)%v.p for x,c in zip(o,TREE[k][1]) for a,_ in x],U); return minors(v.pi,np.array([X for x in o for _,X in x],U),s)[0],s
def elements_at(v,z,b):
    """{(k, label): (minors (2,C(r,k),1), s (2,1))} of sqrt(Delta) (Y_+ - Y_-) for the four-mass box b, z (n,4,1)."""
    out={}
    for k in {k for k,_,_ in SOL[b][1]}:
        for l in {l for q,l,_ in SOL[b][1] if q==k}:
            root,two=(oneloop9.fourmass2 if k==2 else oneloop9.fourmass3)(v,z,l) if n==9 else (lambda x: (x[0],dict(x[1])[l[2]]))(fourmass10.elements(v,z,b,k))
            s=np.array([two[0][0]*root%v.p,two[1][0]*v.neg(root)%v.p],U); out[k,l]=(minors(v.pi,np.array([C[:,4:] for _,C in two],U),s)[0],s)
    return out
def rotate(v,z,t,k):
    """The matrix that brings k x k minors from the gauge of the twistors rotated by t to that of z (n,4)."""
    E=dual(v,np.roll(z,-t,0)[:,:,None])[:,:,0]; c=[(i-t)%n for i in range(4,n)]; S=list(itertools.combinations(range(r),k)); return np.array([[int(det0(E[np.ix_(a,[c[j] for j in b])][:,:,None],v.pi)[0]) for b in S] for a in S],U)
def random_points(p,N,seed):
    """N points without vanishing four-brackets where the cuts of the four-mass representatives are rational."""
    v=V(p); rng=np.random.default_rng(seed); got=[]
    while sum(x.shape[2] for x in got)<N:
        if n==10: z=fourmass10.square_points(v,N,rng)
        else:
            z=rng.integers(1,p,size=(n,4,20000)).astype(U)
            for m in range(n): d=oneloop9.disc(lambda i,j: det0(np.stack([z[(i-1)%n],z[i],z[(j-1)%n],z[j]]),p),p,oneloop9.fourmass_box(m)); z=z[...,v.pw(d,(p-1)//2)==1]
        for q in itertools.combinations(range(n),4): z=z[...,det0(z[list(q)],p)!=0]
        got.append(z)
    return np.concatenate(got,2)[...,:N]
def pmat(p,A,B,k):
    """The matrix of <A_i, B_j> for two sets of k and r - k terms (minors, s, group, groups) at one point."""
    (a,sa,ga,na),(b,sb,gb,nb)=A,B; j,sg=complement_(k); b=b[:,j].copy(); P=U(p)
    for c,x in enumerate(sg):
        if x: b[:,c]=(P-b[:,c])%P
    return orbit_pairs(p,(a,sa,ga,na),(b,sb,gb,nb))
def complement_(k):
    ix={S:i for i,S in enumerate(itertools.combinations(range(r),r-k))}; S=list(itertools.combinations(range(r),k)); return [ix[tuple(c for c in range(r) if c not in q)] for q in S],[(sum(q)-k*(k-1)//2)%2 for q in S]
class Point:
    """One external point: kinematics, val, c0 and sg as in fix_oneloop.at_point, and the L_k as vectors on the invariants of every rotation."""
    def __init__(s,p,z,I,tr):
        """z (n,4,1); I = {t: {k: terms}} in the gauges of the rotated twistors; tr = {k: terms of the tree}."""
        s.p=p; v=s.v=V(p); s.Z=z; s.z=z[:,:,0].astype(object); cuts.p=p; cuts.F=GF(p); s.la,s.x,s.eta=spinors(s.z,n,r); x=s.x; s.ys={b:cut_points(b,x) for b in bx}; s.ys={b:y for b,y in s.ys.items() if y}
        pl=[pluecker(i) for i in x]; x2=lambda e,y: br(*(y[e[0][0]]-y[e[0][1]]))*br(*(y[e[1][0]]-y[e[1][1]]))%p; s.val={}; s.c0={}; s.sg={}; off=np.cumsum([0]+SIZES); s.I=I; s.tr=tr
        s.box={}; s.odd={}                                                 # {k: {box: vector}}: L_k = box + odd at the first solution, box - odd at the second
        extra={(t,k):[] for t in I for k in range(1,r)}; el={}
        for b in s.ys:                                                     # the elements of the four-mass boxes are further columns
            q,t=ROT[b]
            if SOL[q][1] and t in I:
                zt=np.roll(z,-t,0); d=elements_at(v,zt,q); f=inv(prod(br(s.la[i-1],s.la[i]) for i in b))
                for (k,l),(M,w) in d.items(): el[b,k,l]=(SIZES[k]+len(extra[t,k]),f); extra[t,k].append((M[:,:,0],w[:,0]))
        s.J={}
        for t in I:
            for k in range(1,r):
                M,w,g=I[t][k]; e=extra[t,k]; M=np.concatenate([M]+[m for m,_ in e]); w=np.concatenate([w]+[a for _,a in e]); g=np.concatenate([g,SIZES[k]+np.repeat(np.arange(len(e)),2)])
                s.J[t,k]=(mm(M,rotate(v,z[:,:,0],t,k),p) if t else M,w,g,SIZES[k]+len(e))
        for b in s.ys:
            q,t=ROT[b]; co,els=SOL[q]; y=[x[(i+t)%n] for i in range(n)]; f=[x2(e,y) for e in numerators(n,q)]; even=sum(w*co[i,0].item() for i,w in enumerate(f))%p
            for k in range(1,r) if t in I else ():
                u=np.zeros(s.J[t,k][3],U)
                for i,w in enumerate(f): u[:SIZES[k]]=(u[:SIZES[k]]+co[i,off[k]:off[k+1]]*U(w))%v.p
                for kk,l,c in els:
                    if kk==k: a,h=el[b,k,l]; u[a]=int(c)*h%p
                s.box[k,b]=u
            for j,y in enumerate(s.ys[b]):
                w={}
                for t5 in pn:
                    if set(b)<set(t5): u,=set(t5)-set(b); w[t5]=det([pl[i] for i in t5]+[pluecker(y)])*inv(br(*(x[u]-y)))%p
                o=list(w.items()); s.val[b,j]={(b,e):x2(e,x) for e in numerators(n,b)}|{(b,"odd"):o[0][1]}
                for t5,a in o: g=a*inv(o[0][1])%p; assert g in (1,p-1) and s.sg.setdefault((t5,b),1 if g==1 else -1)==(1 if g==1 else -1)
                s.c0[b,j]=(even+sum(a*int(SOL[t5][0][0,0]) for t5,a in o))%p
                if j: assert (s.val[b,0][b,"odd"]+s.val[b,1][b,"odd"])%p==0; continue
                for k in range(1,r):
                    u=np.zeros(SIZES[k],U)
                    for t5,a in o: u=(u+SOL[t5][0][0,off[k]:off[k+1]]*U(a))%v.p
                    s.odd[k,b]=u
def rows(L,bs,k,m):
    """The vectors of the boxes bs as a matrix with m columns."""
    A=np.zeros((len(bs),m),U)
    for i,b in enumerate(bs): u=L[k,b]; A[i,:len(u)]=u
    return A
def sample(i):
    """As fix_oneloop.sample, and for every pair the residues of every f-graph."""
    p=P0; s=Point(p,ZZ[:,:,[i]],*AT(i)); v=s.v; q=U(p); cu=Cut(n,p,TERMS,s.x,s.ys); Ar=int(mhvbar(v,s.Z)[0]); iA=inv(Ar); lb=[b for b in left if b in s.ys]; li={b:a for a,b in enumerate(lb)}; have=[b for b in bx if b in s.ys]; hi={b:a for a,b in enumerate(have)}
    S=np.zeros((2,2,len(lb),len(have)),U)                                    # sum_k <L_k(b1), L_{r-k}(b2)>, box and odd parts
    a1=np.zeros((r,2,len(have)),U); tk={}
    for k in range(1,r):
        tt=(s.tr[k][0],s.tr[k][1],np.zeros(len(s.tr[k][1]),int),1); f=U(SCALE) if 2*k==r else U(1)
        for t1 in sorted({ROT[b][1] for b in lb}|{0}):                      # the odd parts of all boxes are in the gauge t = 0
            X=s.J[t1,k]; bl=[b for b in lb if ROT[b][1]==t1]; li1=[li[b] for b in bl]; G=[(0,li1,rows(s.box,bl,k,X[3]))]+([(1,list(range(len(lb))),rows(s.odd,lb,k,X[3]))] if t1==0 else [])
            for t in s.I:
                Y=s.J[t,r-k]; m=pmat(p,X,Y,k); bs=[b for b in have if ROT[b][1]==t]; h=[hi[b] for b in bs]; Q=[(0,h,rows(s.box,bs,r-k,Y[3]).T)]+([(1,list(range(len(have))),rows(s.odd,have,r-k,Y[3]).T)] if t==0 else [])
                for e,a,g in G:
                    M=mm(g,m,p)
                    for e2,h,R in Q: S[e,e2][np.ix_(a,h)]=(S[e,e2][np.ix_(a,h)]+mm(M,R,p)*f)%q
                if t1==0:
                    T=pmat(p,tt,Y,k)
                    for e2,h,R in Q: a1[r-k,e2,h]=mm(T,R,p)[0]
        if 2*k<r: Y=s.tr[r-k]; tk[k]=int(pmat(p,tt,(Y[0],Y[1],np.zeros(len(Y[1]),int),1),k)[0,0])*iA%p
    sj=lambda j: 1 if j==0 else -1; tl=lambda k,b,j: int(a1[k,0,hi[b]])+sj(j)*int(a1[k,1,hi[b]])                      # <T_{r-k}, L_k(b,j)>
    A={(b,j,k):(tl(r-k,b,j)-tl(k,b,j))*iA%p for b,j in s.val for k in range(1,(r+1)//2)}; out={}; ctl={}
    for b1,b2 in PAIRS:
        if b1 not in li or b2 not in hi: continue
        t=SEL[b1,b2]; E=cu.E[t]; w=cu.w[t]; g=GR[t]; at=np.nonzero(np.r_[True,g[1:]!=g[:-1]])[0] if len(t) else np.zeros(0,int); gs=g[at]; col=[cu.P[(a,n)] for a in range(n)],[cu.P[(a,n+1)] for a in range(n)]; W=[]
        for f,b in ((0,b1),(1,b2)): W.append([])
        for f,b in ((0,b1),(1,b2)):
            for j in (0,1):
                u=np.ones(len(t),U)
                for a in range(n):
                    if a not in b: u=u*cu.v[b,j][a][E[:,col[f][a]]+OFF]%q
                W[f].append(u)
        e12=E[:,cu.P[(n,n+1)]]+OFF; cl=[]; x,y=li[b1],hi[b2]
        for j1 in (0,1):
            for j2 in (0,1):
                if (b1,j1)==(b2,j2): continue
                c=w*W[0][j1]%q*W[1][j2]%q*cu.tab(int(br(*(s.ys[b1][j1]-s.ys[b2][j2]))))[e12]%q; c=np.add.reduceat(c,at)%q if len(t) else np.zeros(0,U); R=sum(int(a)*CG[h] for a,h in zip(c,gs))
                LL=int(S[0,0,x,y])+sj(j1)*int(S[1,0,x,y])+sj(j2)*int(S[0,1,x,y])+sj(j1)*sj(j2)*int(S[1,1,x,y]); out[b1,j1,b2,j2]=(R-iA*LL-s.c0[b1,j1]*s.c0[b2,j2]*inv(2))%p; cl.append(c.astype(np.uint32))
        ctl[b1,b2]=(gs,np.array(cl,np.uint32))
    return s.val,s.c0,A,tk,out,s.sg,ctl
def extra(q):
    """The residues of the f-graphs GQ[q] in the order of the equations of one_pair."""
    return np.concatenate([d[6][q][1] for d in fix_oneloop.DAT if q in d[6]]).astype(U)
def batch_inv(a):
    """The invariants of all rotations and the trees at a batch of points."""
    t,l=a; v=V(P0); z=ZZ[:,:,l]; return (t,l,invariants_at(v,np.roll(z,-t,0))) if t>=0 else (t,l,{k:tree_at(v,z,k) for k in range(1,r)})
def evaluate_points(N,procs,ch=6):
    """AT(i) = (I, tr) for Point, from files in memory."""
    global AT
    L=[list(range(a,min(N,a+ch))) for a in range(0,N,ch)]; ts=sorted({t for _,t in ROT.values()}); D={}
    with Pool(procs) as po:
        for t,l,d in po.imap_unordered(batch_inv,[(t,l) for t in [-1]+ts for l in L],chunksize=1):
            for a,i in enumerate(l): D[t,i]={k:tuple(x[...,a].astype(np.uint32) if x.ndim>1 else x for x in y) for k,y in d.items()}
    u=lambda y: tuple(x.astype(U) if x.dtype==np.uint32 else x for x in y)
    AT=lambda i: ({t:{k:u(y) for k,y in D[t,i].items()} for t in ts},{k:u(y) for k,y in D[-1,i].items()})
def compare(i):
    """The fixed L_k, k = 0..r, against products of four trees, in three random fermionic directions, on both solutions of the cuts of all boxes."""
    from cuts9 import NW
    p=P0; I,tr=AT(i); s=Point(p,ZZ[:,:,[i]],I,tr); v=s.v; rng=np.random.default_rng(300+i); FX=pickle.load(open(f"fixed{n}_{p}.pkl","rb")); cnt=Counter(); W={k:rng.integers(1,p,size=(NW,r,k)).astype(object) for k in range(1,r)}
    W[0]=np.zeros((1,r,0),object); W[r]=np.eye(r,dtype=object)[None]; tw=originals([[cuts.F(int(w)) for w in l] for l in s.z],cuts.F); Y={}; T={}; lam={0:1,r:1}; mi=lambda k,j: np.array([det(W[k][j][list(q)]) for q in itertools.combinations(range(r),k)],object)
    for k in range(1,r):
        ev=lambda M,w,g,m: np.array([(lambda u: [int(sum(u[g==h])%p) for h in range(m)])(w.astype(object)*np.array([pow(int(c),4,p) for c in M.astype(object)@mi(k,j)%p],object)%p) for j in range(NW)],object).T if m==1 else group(M,w,g,m,[mi(k,j) for j in range(NW)],p)
        for t in I: Y[t,k]=ev(*s.J[t,k])
        T[k]=ev(tr[k][0],tr[k][1],np.zeros(len(tr[k][1]),int),1)[0]
        A=[sum(a.v*pow(det(np.array([[w.v for w in l[4:]] for l in C],object)@W[k][j]%p),4,p) for a,C in amplitude(tw,k,cuts.F))%p for j in range(NW)]; q={a*inv(b)%p for a,b in zip(T[k],A)}; assert len(q)==1,"tree"; lam[k],=q
    Ar=int(mhvbar(v,s.Z)[0]); cuts.unit=np.eye(10,dtype=object); s4,=set(four_points(np.random.default_rng(5))); spinors(s.z,n,r); pref=PT(s.la)*inv(br(s.la[0],s.la[1]))**4%p
    for b in s.ys:
        for j,y in enumerate(s.ys[b]):
            plans=[corner(a,b[(c+1)%4],c,y,s.x,s.la,s.eta,r) for c,a in enumerate(b)]; S={k:[0]*len(W[k]) for k in W}
            for x in itertools.product(*plans):
                k=sum(a[0] for a in x)+2
                if 0<=k<=r:
                    M=np.vstack([a[2] for a in x]); c=pref*prod(a[1] for a in x)%p
                    for h in range(len(W[k])): S[k][h]=(S[k][h]+c*pow(det(np.hstack([M[:,:6],M[:,6:]@W[k][h]%p])),4,p))%p
            q=s.val[b,j]; num=lambda f: (sum(f[0][i]*w for i,w in q.items() if i[1]!="odd")+q[b,"odd"]*sum(s.sg[t5,b]*w for t5,w in zip(pn,f[1]) if (t5,b) in s.sg))%p
            o=num(FX[0]); s0=s4*S[0][0]%p; s1=s4*S[r][0]*inv(Ar)%p; half=s.c0[b,j]*inv(2)
            cnt["k = 0 and r",f"with O {'+' if (half+o-s0)%p==0 and (half-o-s1)%p==0 else ''}{'-' if (half-o-s0)%p==0 and (half+o-s1)%p==0 else ''}"]+=1
            for k in range(1,r):
                J=0 if 2*k==r else num(FX[min(k,r-k)])*(1 if 2*k<r else -1); u=s.box[k,b].astype(object); L=u@Y[ROT[b][1],k][:len(u)]+(1 if j==0 else -1)*(s.odd[k,b].astype(object)@Y[0,k][:SIZES[k]])
                cnt[f"k = {k}",all((s4*inv(lam[r-k])*a-int(l)-J*t)%p==0 for a,l,t in zip(S[k],L,T[k]))]+=1
    return cnt
def group(M,w,g,m,W,p):
    """Values (groups, directions) of the invariants."""
    P=U(p); out=np.zeros((m,len(W)),U)
    for j,a in enumerate(W): t=(M*a.astype(U)%P).sum(1)%P; t=t*t%P; t=t*t%P*w%P; np.add.at(out[:,j],g,t)
    return (out%P).astype(object)
if __name__=="__main__":
    mode,n=sys.argv[1],int(sys.argv[2]); setup(n); t0=time.time(); say=lambda *a: print(*a,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__" and mode=="terms":
    OKM=masks(); fg=load_fgraphs(n-2); R=[None]*len(fg); tot=0
    with Pool(int(sys.argv[3])) as po:
        for g,T,m in po.imap_unordered(graph_terms,[(g,e,num) for g,(e,num,*_) in enumerate(fg)],chunksize=1): R[g]=T; tot+=m
    E=np.concatenate(R); P={q:i for i,q in enumerate(itertools.combinations(range(n+2),2))}
    for a in range(n):
        for d in (1,2): E[:,P[tuple(sorted((a,(a+d)%n)))]]+=1
    assert not any(E[:,P[tuple(sorted((a,(a+1)%n)))]].any() for a in range(n)) and E.min()>=-OFF and E.max()<2*OFF; np.savez(f"terms{n}.npz",E=E,g=np.repeat(np.arange(len(fg)),[len(x) for x in R]),graphs=fingerprint(fg))
    say(f"n={n}: f-graphs {len(fg)}, pairs {len(PAIRS)}, labelled cycles {tot}, terms with the poles of a pair {len(E)}, graphs without one {sum(len(x)==0 for x in R)}, exponents {E.min()}..{E.max()}")
if __name__=="__main__" and mode=="check":
    c,E,P=twofree.two_point_terms(n); d=np.load(f"terms{n}.npz"); fg=load_fgraphs(n-2); same_graphs(d,fg); OKM=masks(); bit=1<<np.arange(n); m0,m1=[((E[:,[P[a,n+f] for a in range(n)]]<0)*bit).sum(1) for f in (0,1)]
    A=Counter((tuple(e),w) for e,w,o in zip(E.tolist(),c,OKM[m0,m1]) if o); B=Counter((tuple(e),fg[g][2]) for e,g in zip(d["E"].tolist(),d["g"])); print(f"n={n}: terms {sum(B.values())} of {len(E)}, the same as in twofree.py: {A==B}")
if __name__=="__main__" and mode in ("fit","compare"):
    p,N,procs=map(int,sys.argv[3:6]); P0=fix_oneloop.P0=p; load(p); ZZ=random_points(p,N,77 if mode=="fit" else 78); evaluate_points(N,procs)
    say(f"n={n} p={p}: boxes {len(bx)}, representatives {len(reps)}, pentagons {len(pn)}, invariants {SIZES+[1]}, scale of L_3 L_3 {rational(SCALE,p) if n==10 else 1}, points {N}")
if __name__=="__main__" and mode=="compare":
    with Pool(procs) as po: c=sum(po.imap_unordered(compare,range(N),chunksize=1),Counter())
    print("fixed one-loop amplitudes against products of four trees:"); [print("  ",*q,m) for q,m in sorted(c.items(),key=str)]; say("done")
if __name__=="__main__" and mode=="fit":
    fg=load_fgraphs(n-2); CG=[c.numerator*pow(c.denominator,-1,p)%p for _,_,c,*_ in fg]; TERMS,GR,SEL=load_terms(p,fg); say(f"f-graphs {len(fg)}, terms {len(GR)}, crossing pairs {len(PAIRS)}, terms per pair {min(map(len,SEL.values()))} to {max(map(len,SEL.values()))}")
    with Pool(procs) as po: DAT=po.map(sample,range(N),chunksize=1)
    say("evaluated"); fix_oneloop.DAT=DAT; fix_oneloop.EXTRA=extra; GQ={q:next(d[6][q][0] for d in DAT if q in d[6]) for q in PAIRS}
    with Pool(procs) as po: S=po.map(fix_oneloop.one_pair,PAIRS,chunksize=4)
    res,done=fix_oneloop.assemble(S); bad=Counter(int(GQ[x[0]][a]) for x in S for a in x[8]); lo=min(bad.get(g,0) for g in range(len(fg)))
    print(f"controls: with the coefficient of f-graph g changed by 1 at least {lo} pairs have no solution; f-graphs not seen:",[g for g in range(len(fg)) if g not in bad]); print("  pairs without solution, for every g:",[bad.get(g,0) for g in range(len(fg))])
    if not done: sys.exit("no complete solution: nothing saved")
    pickle.dump(res,open(f"fixed{n}_{p}.pkl","wb"))
    say("done")
