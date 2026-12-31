"""Trees at n = 10 without assuming the reflection symmetry (only cyclicity), after tree10.py.

Split every space of cyclic invariants into reflection-even (E) and reflection-odd (O) sums. The correlator is even, so the equations separate:
the even products E E + O O must give the correlator, and the odd products E O + O E must give zero. The ansatz has a unique solution, equal
to that of tree10.py, if both sets of products are independent; then the O O coefficients come out zero.
If a sector has relations, its null vectors are printed by block and saved.
usage: dims p procs | fit p procs [odd|even]   (needs glue10_3.pkl and basis10_{p}.pkl)"""
import tree10
from tree10 import *
def terms_of(v,z,k,fs,T):
    """The invariants as fourth powers sum s (minors . b)^4: (minors (terms,C(6,k),N), s (terms,N), group), group = 2 i for the rotations of cell i and
    2 i + 1 for those of its reflection. extra10.CELL_B stands for the sum over its two solutions (five terms for each rotation)."""
    M=[None]*len(fs); S=[None]*len(fs); ix=[i for i,f in enumerate(fs) if f!=CELL_B or k!=3]
    for l in range(0,len(ix),60):
        J=ix[l:l+60]
        for i,x in zip(J,symmetrised(v,z,k,[fs[i] for i in J],T)): S[i]=np.array([s for s,_ in x],U); M[i]=minors(v.pi,np.array([X for _,X in x],U),S[i])[0]
    for i in set(range(len(fs)))-set(ix):
        o=[]
        for q in (0,1):
            for t in range(n): w,s,C=cell_B(v,np.roll(z[::-1] if q else z,-t,0)); C=np.roll(C,t,1); o+=trace_terms(w,s,minors2(w,(C[:,::-1] if q else C)[:,4:]))
        S[i]=np.array([g for g,_ in o],U); M[i]=np.array([m for _,m in o],U)
    return np.concatenate(M),np.concatenate(S),np.concatenate([np.repeat([2*i,2*i+1],len(x)//2) for i,x in enumerate(S)])
def halves(a):
    """Values of the sums over the 10 rotations, and over the 10 rotations of the reflection, of a slice of the listed cells."""
    p,k,seed,N,start,fs=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U); W=rng.integers(1,p,size=(r,k,N)).astype(U)
    M,s,g=terms_of(v,z,k,fs,TT); b=minors(p,W.transpose(1,0,2)[None],np.ones((1,N),U))[0][0]; x=np.zeros((2*len(fs),N),U); np.add.at(x,g,s*v.pw((M*b[None]%v.p).sum(1)%v.p,4)%v.p); x%=v.p
    return (k,seed,start),x[::2],x[1::2]
def sectors(p,z,L,T):
    """At every point the even products [E1 E5, O1 O5, E2 E4, O2 O4, E3 E3, O3 O3] and the odd ones [E1 O5, O1 E5, E2 O4, O2 E4, E3 O3].
    L[k] = (cells, positions of the even basis, positions of the odd basis)."""
    v=V(p); N=z.shape[2]; M={}; two=U(2)
    for k in range(1,6):
        M[k]=terms_of(v,z,k,L[k][0],T)+(2*len(L[k][0]),)
    ev,od=[],[]
    for q in range(N):
        e,d=[],[]
        for k in (1,2,3):
            j,sg=complement(None,k); (a,sa,ga,oa),(b,sb,gb,ob)=M[k],M[r-k]; b=b[:,j,q].copy()
            for c,x in enumerate(sg):
                if x: b[:,c]=v.neg(b[:,c])
            t=orbit_pairs(p,(a[:,:,q],sa[:,q],ga,oa),(b,sb[:,q],gb,ob),k==3)
            if k==3: t=np.triu(t); t=t+np.triu(t,1).T
            pp,pm,mp,mm=t[::2,::2],t[::2,1::2],t[1::2,::2],t[1::2,1::2]; ne=lambda x: v.p-x
            E1,O1,E2,O2=L[k][1],L[k][2],L[r-k][1],L[r-k][2]; EE=((pp+pm+mp+mm)%v.p)[np.ix_(E1,E2)]; OO=((pp+ne(pm)+ne(mp)+mm)%v.p)[np.ix_(O1,O2)]
            EO=((pp+ne(pm)+mp+ne(mm))%v.p)[np.ix_(E1,O2)]; OE=((pp+pm+ne(mp)+ne(mm))%v.p)[np.ix_(O1,E2)]
            if k==3:
                for Q in (EE,OO): i,h=np.triu_indices(len(Q)); e.append(Q[i,h]*np.where(i==h,1,2).astype(U)%v.p)
                d.append((EO*two%v.p).ravel())
            else: e+=[(EE*two%v.p).ravel(),(OO*two%v.p).ravel()]; d+=[(EO*two%v.p).ravel(),(OE*two%v.p).ravel()]
        ev.append(np.concatenate(e).astype(np.uint32)); od.append(np.concatenate(d).astype(np.uint32))
    return np.array(ev),np.array(od)
def null(E,pv,nc,p):
    """The null vectors of the first nc columns of an echelon form with unit pivots, by back substitution; one for each free column."""
    P=U(p); pv=[c for c in pv if c<nc]; free=sorted(set(range(nc))-set(pv)); X=np.zeros((len(free),nc),U)
    for x,f in zip(X,free):
        x[f]=1
        for i in range(len(pv)-1,-1,-1):
            c=pv[i]
            if c<f: x[c]=(P-(E[i,c+1:f+1]*x[c+1:f+1]%P).sum()%P)%P
    return X
def describe(X,blocks,p,file):
    """Print each null vector block by block: support, rank and size of the rational coefficients."""
    for q,x in enumerate(X):
        o=0; x=x*U(pow(int(x[np.nonzero(x)[0][0]]),-1,p))%U(p)
        for name,a,b in blocks:
            m=a*b if b else a*(a+1)//2; y=x[o:o+m]; o+=m; c=[rational(int(t),p) for t in y]
            if b: M=y.reshape(a,b)
            else: M=np.zeros((a,a),U); i,j=np.triu_indices(a); M[i,j]=y; M[j,i]=y
            print(f"null vector {q}, {name}: nonzero {int((y!=0).sum())} of {m}, rank {gr.rank(M,p)}, rows {int((M!=0).any(1).sum())}, columns {int((M!=0).any(0).sum())}, largest numerator/denominator {max(abs(t[0]) for t in c)}/{max(t[1] for t in c)}",flush=True)
        assert o==len(x)
    if len(X): pickle.dump({"X":X,"blocks":blocks},open(file,"wb"))
def same(b,de,old):
    d0={k:len(x) for k,x in old["basis"].items()}; assert all(LL[k][0][:d0[k]]==old["basis"][k] for k in d0); i,j=np.triu_indices(de[3]); q=(i<d0[3])&(j<d0[3])
    return not b[4][~q].any() and np.array_equal(np.concatenate([b[0],b[2],b[4][q]]),old["x"])
def batch(a):
    p,seed,N=a
    for q in range(4):
        try: s=seed+10**6*q; z=np.random.default_rng(s).integers(1,p,size=(n,4,N)).astype(U); y=lhs((n,p,s,N,TG)); return sectors(p,z,LL,TT)+(y.astype(np.uint32),)
        except ZeroDivisionError: print("batch",seed,"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
if __name__=="__main__" and sys.argv[1]!="none":
    p=tree10.P0=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time(); TT=table(); B=pickle.load(open(f"basis10_{p}.pkl","rb")); tree10.LIB=tree10._lib()
if __name__=="__main__" and sys.argv[1]=="dims":
    F={k:B[k]+[f for f in representatives(k,TT)+([CELL_B] if k==3 else []) if f not in set(B[k])] for k in B}                       # the even basis first: the odd one then reuses its cells
    J=[(p,k,s,50,a,F[k][a:a+25]) for k,m in ((3,10),(2,5),(4,5),(1,1),(5,1)) for s in range(m) for a in range(0,len(F[k]),25)]
    with Pool(procs) as po: R={q:(x,y) for q,x,y in po.map(halves,J,chunksize=1)}
    L={}; P=U(p)
    for k in range(1,6):
        S=sorted({q[1] for q in R if q[0]==k}); x,y=[np.concatenate([np.concatenate([R[q][i] for q in sorted(R) if q[0]==k and q[1]==s]) for s in S],1) for i in (0,1)]
        e=gr.ech(((x+y)%P).T,p,False)[1]; o=gr.ech(((x+P-y)%P).T,p,False)[1]; assert e[:len(B[k])]==list(range(len(B[k])))
        C=sorted(set(e)|set(o)); L[k]=([F[k][i] for i in C],[C.index(i) for i in e],[C.index(i) for i in o])
        print(f"k={k}: even {len(e)}, odd {len(o)}, cells {len(C)}, points {x.shape[1]}, rotations only {gr.rank(np.concatenate([x,y]).T,p)}",f"{time.time()-t0:.0f}s",flush=True)
    pickle.dump(L,open(f"basis10rot_{p}.pkl","wb"))
if __name__=="__main__" and sys.argv[1]=="fit":
    LL=pickle.load(open(f"basis10rot_{p}.pkl","rb")); de={k:len(LL[k][1]) for k in LL}; do={k:len(LL[k][2]) for k in LL}; TG=terms(n); tri=lambda m: m*(m+1)//2
    size=[de[1]*de[5],do[1]*do[5],de[2]*de[4],do[2]*do[4],tri(de[3]),tri(do[3])]; ne=sum(size); no=de[1]*do[5]+do[1]*de[5]+de[2]*do[4]+do[2]*de[4]+de[3]*do[3]; ch=64 if ne>1000 else 16; N=-(-(max(ne,no)+150)//ch)*ch
    print(f"n=10 p={p}: even dimensions {de}, odd {do}; even products {ne}, odd products {no}, points {N}",f"{time.time()-t0:.0f}s",flush=True)
    A=np.empty((N,ne+1),np.uint32); O=np.empty((N,no),np.uint32)
    with Pool(procs) as po:
        for i,(e,d,y) in enumerate(po.imap(batch,[(p,20000+i,ch) for i in range(N//ch)],chunksize=1)): A[i*ch:(i+1)*ch,:ne]=e; A[i*ch:(i+1)*ch,ne]=y; O[i*ch:(i+1)*ch]=d
    print(f"evaluated {time.time()-t0:.0f}s",flush=True)
    part=sys.argv[4] if len(sys.argv)>4 else "both"
    if part!="even":
        if part=="odd": del A
        E,pv=gr.ech(O,p,False); print("odd sector: rank",len(pv),"of",no,f"{time.time()-t0:.0f}s",flush=True)
        describe(null(E,pv,no,p),[("E1 O5",de[1],do[5]),("O1 E5",do[1],de[5]),("E2 O4",de[2],do[4]),("O2 E4",do[2],de[4]),("E3 O3",de[3],do[3])],p,f"null_odd_{p}.pkl"); del E
        if part=="odd": sys.exit()
    del O
    E,pv=gr.ech(A,p); r_=sum(c<ne for c in pv); ok=ne not in pv; print("even sector: rank",r_,"of",ne,"; correlator in the span:",ok,f"{time.time()-t0:.0f}s",flush=True)
    describe(null(E,pv,ne,p),[("E1 E5",de[1],de[5]),("O1 O5",do[1],do[5]),("E2 E4",de[2],de[4]),("O2 O4",do[2],do[4]),("E3 E3",de[3],0),("O3 O3",do[3],0)],p,f"null_even_{p}.pkl")
    if r_==ne and ok:
        x=E[:ne,-1]; c=np.cumsum([0]+size); b=[x[c[i]:c[i+1]] for i in range(6)]; print("nonzero coefficients of O1 O5, O2 O4, O3 O3:",[int((b[i]!=0).sum()) for i in (1,3,5)])
        w,info=factors(np.concatenate([b[0],b[2],b[4]]),de)
        for k,a_,b_,rr,nz,h1,h2 in info: print(f"E_{k} x E_{r-k}: {a_}x{b_}, rank {rr}, nonzero rows {nz}, largest numerator/denominator {h1}/{h2}")
        f=f"trees10_{p}.pkl"
        if os.path.exists(f): print("equal to the solution of tree10.py, the new basis elements having coefficient zero:",same(b,de,pickle.load(open(f,"rb"))))
        pickle.dump({"x":x,"L":LL},open(f"trees10rot_{p}.pkl","wb"))
