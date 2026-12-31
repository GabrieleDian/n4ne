"""The freedom left in the one-loop amplitudes by F^(n-3) is fixed by F^(n-2), without an ansatz for the two-loop amplitudes (twofree.py).

oneloop.py gives one solution L_k; all others are L_k + T_k J_k with J_(r-k) = -J_k, J_k a constant combination of the integrands (boxes with numerators, odd
pentagons). On a crossing pair of cuts, with T_0 = 1 and in the choice L_0 = 0, L_r = c T_r:
    R = A_r Res H^(2)(y1,y2) - sum_k L_k(y1) L_(r-k)(y2) = sum_(k<r/2) [J_k(y1) a_k(y2) + J_k(y2) a_k(y1) - 2 t_k J_k(y1) J_k(y2)],
    a_k(y) = T_k L_(r-k)(y) - T_(r-k) L_k(y),  t_k = T_k T_(r-k).
For k = 0 this is A_r [c(y1) c(y2)/2 - 2 O(y1) O(y2)], J_0 = c/2 + O: only O x O enters, so O has a free sign, which exchanges MHV and anti-MHV.
At a box all odd pentagons that contain it have the same residue up to a sign, opposite at the two solutions. So the unknowns at a box are the
coefficients of its numerators and one odd number, the signed sum over those pentagons; the pentagons follow from the odd numbers of all boxes. For
every pair of boxes the products of coefficients are taken as independent unknowns, so the system is linear. usage: n p points procs [pairs=<m>] [control=<graph>]
n p points procs compare: the result against products of four trees. (In the directory of recovered{n}_{p}.npz, oneloop{n}_{p}.npz; m random crossing pairs besides one for every box)"""
import twofree, pickle
from twofree import *
from oneloop import basis
from pairs import pair, minors
from n4ne.bcfw import amplitude, originals
inv_=lambda a,p: pow(int(a),-1,p)
def load(n,p):
    r=n-4; d=np.load(f"oneloop{n}_{p}.npz"); co={eval(k):int(w) for k,w in zip(d["labels"].tolist(),d["particular"])}; t=np.load(f"recovered{n}_{p}.npz"); return basis(n,p),co,{k:t[f"t{k}"].astype(object) for k in range(1,r)}
def integrands(n): return [(b,e) for b in boxes(n) for e in numerators(n,b)]+[(b,"odd") for b in boxes(n)]
def at_point(n,p,seed):
    """At one external point: the kinematics, the invariants X, the trees T as vectors on X, and for every box and cut solution (b, j) the residues val of
    the integrands, c0, and L[b,j,k] as a vector on X[k]; sg = the signs of the pentagons at the boxes."""
    r=n-4; cuts.p=p; cuts.F=GF(p); v,Z,z=external(n,p,seed); la,x,eta=spinors(z,n,r); bx=boxes(n); ys={b:cut_points(b,x) for b in bx}; B,co,t=DATA
    X={}; ex={k:0 for k in B}; root={}
    for k in B:
        I=[x_[0] for _,x_ in invariants(v,Z,k,B[k])[0]]
        if n==8 and k==2:
            for i,f in enumerate(FOURMASS8):
                b=tuple(sorted((j+1)%8 for j in range(8) if f[j]==j+1)); two=invariants(v,Z,2,[f])[0][0][1]; root[b]=(i,int(solve_cell.root[0])*det(z[:4])**2*inv(prod(br(la[i_-1],la[i_]) for i_ in b))%p); I+=two
            ex[2]=4
        X[k]=(I,)
    T={k:np.concatenate([t[k],np.zeros(ex[k],object)]) for k in B}; pl=[pluecker(i) for i in x]; val={}; c0={}; L={}; sg={}
    cf=lambda b,e,k: np.array([co[(b,k,e,j)] for j in range(len(B[k]))]+[0]*ex[k],object)
    for b in bx:
        for j,y in enumerate(ys[b]):
            q={(b,e):br(*(x[e[0][0]]-x[e[0][1]]))*br(*(x[e[1][0]]-x[e[1][1]]))%p for e in numerators(n,b)}
            for t5 in pents(n):
                if set(b)<set(t5): u,=set(t5)-set(b); q[(t5,"odd")]=det([pl[i] for i in t5]+[pluecker(y)])*inv(br(*(x[u]-y)))%p
            o=[(t5,w) for (t5,e),w in q.items() if e=="odd"]; val[b,j]={i:w for i,w in q.items() if i[1]!="odd"}|{(b,"odd"):o[0][1]}
            for t5,w in o: g=w*inv(o[0][1])%p; assert g in (1,p-1) and sg.setdefault((t5,b),g)==g
            if j: assert (val[b,0][b,"odd"]+val[b,1][b,"odd"])%p==0
            c0[b,j]=sum(w*co[(i[0],0,i[1],0)] for i,w in q.items())%p
            for k in B: L[b,j,k]=sum(w*cf(i[0],i[1],k) for i,w in q.items())%p
            if b in root: i,w=root[b]; w=w*co[(b,"sqrt",None,0)]; L[b,j,2][len(B[2])+2*i:len(B[2])+2*i+2]+=np.array([w,-w],object)
    return v,Z,z,la,x,eta,ys,X,T,val,c0,L,sg
def sample(a):
    """The residues of the integrands, c, a_k / A_r, t_k / A_r, and R / A_r for the pairs."""
    n,p,seed=a; r=n-4; v,Z,z,la,x,eta,ys,X,T,val,c0,L,sg=at_point(n,p,seed); B=DATA[0]; C=Cut(n,p,TERMS,x,ys); Ar=int(mhvbar(v,Z)[0])
    P={k:pair(p,*[minors(p,np.array([q[1] for q in X[l][0]],U),np.array([q[0] for q in X[l][0]],U)) for l in (k,r-k)],r)[:,:,0].astype(object) for k in B}
    PT_={k:P[k].dot(T[r-k])%p for k in B}; A={(b,j,k):int(L[b,j,r-k].dot(PT_[r-k])-L[b,j,k].dot(PT_[k]))%p for b,j in val for k in range(1,(r+1)//2)}; tk={k:int(T[k].dot(PT_[k]))%p for k in range(1,(r+1)//2)}
    iA=inv(Ar); PL={}; out={}
    for b1,b2 in PAIRS:
        for j1 in range(len(ys[b1])):
            for j2 in range(len(ys[b2])):
                if (b1,j1)==(b2,j2): continue
                for k in B:
                    if (b2,j2,k) not in PL: PL[b2,j2,k]=P[k].dot(L[b2,j2,r-k])%p
                R=C.residue(b1,j1,b2,j2)[0]
                out[b1,j1,b2,j2]=(R-iA*sum(int(L[b1,j1,k].dot(PL[b2,j2,k])) for k in B)-c0[b1,j1]*c0[b2,j2]*inv(2))%p
    return val,c0,{q:w*iA%p for q,w in A.items()},{k:w*iA%p for k,w in tk.items()},out,{q:1 if g==1 else -1 for q,g in sg.items()}
EXTRA=None                                                             # controls (fix_large.py): pair -> the change of R in the same order of equations
def one_pair(q):
    """Unknowns: O_i O_i' (k = 0), and for 0 < k < r/2 the coefficients of J_k at b1, at b2 and their products."""
    b1,b2=q; p=P0; ks=range(1,(r+1)//2); rows=[]
    I1,I2=[[(b,e) for e in numerators(n,b)]+[(b,"odd")] for b in q]; same=b1==b2
    for val,c0,A,tk,R,*_ in DAT:
        for j1 in (0,1):
            for j2 in (0,1):
                if (b1,j1,b2,j2) not in R: continue
                u=[val[b1,j1][i] for i in I1]; w=[val[b2,j2][i] for i in I2]; W=[(i,j) for i in range(len(I1)) for j in range(len(I2)) if not same or i<=j]
                pr=[(u[i]*w[j]+(u[j]*w[i] if same and i!=j else 0))%p for i,j in W]; row=[-2*x%p for x in pr]
                for k in ks:
                    if same: row+=[(x*A[b2,j2,k]+y*A[b1,j1,k])%p for x,y in zip(u,w)]
                    else: row+=[x*A[b2,j2,k]%p for x in u]+[x*A[b1,j1,k]%p for x in w]
                    row+=[-2*tk[k]*x%p for x in pr]
                rows.append(row+[R[b1,j1,b2,j2]])
    M=np.array(rows,U); nu=M.shape[1]-1; bad=[]
    if EXTRA: X=EXTRA(q); E,pv=gr.ech(np.concatenate([M,X],1),p); rk=sum(c<nu for c in pv); bad=[a for a in range(X.shape[1]) if E[rk:,nu+1+a].any()]; E=E[:,:nu+1]
    else: E,pv=gr.ech(M,p)
    ok=nu not in pv; rk=sum(c<nu for c in pv); free=[c for c in range(nu) if c not in pv]; sol=lambda c: int(E[pv.index(c),nu]) if ok and c in pv and not E[pv.index(c),free].any() else None
    o=0; OO={(I1[i],I2[j]):sol(m) for m,(i,j) in enumerate(W)}; o=len(W); J={}; Q={}
    for k in ks:
        for l in ((I1,) if same else (I1,I2)):
            for i in l: J[k,i]=sol(o); o+=1
        for i,j in W: Q[k,I1[i],I2[j]]=sol(o); o+=1
    return (q,len(rows),nu,rk,ok,OO,J,Q)+((bad,) if EXTRA else ())
def signs():
    """The signs of the pentagons at the boxes, the same at all points."""
    out={}
    for d in DAT:
        for q,g in d[5].items(): assert out.setdefault(q,g)==g
    return out
def check(res):
    """The factorised solution in all original equations: (number, all satisfied)."""
    p=P0; sg=signs(); pn=pents(n); m=0; good=True; odd={k:{b:sum(sg[t,b]*w for t,w in zip(pn,f[1]) if (t,b) in sg)%p for b in boxes(n)} for k,f in res.items()}
    for val,c0,A,tk,R,*_ in DAT:
        V_={(k,q):(sum(f[0][i]*w for i,w in val[q].items() if i[1]!="odd")+val[q][q[0],"odd"]*odd[k][q[0]])%p for k,f in res.items() for q in val}
        for (b1,j1,b2,j2),w in R.items():
            x,y=(b1,j1),(b2,j2); t=-2*V_[0,x]*V_[0,y]+sum(V_[k,x]*A[b2,j2,k]+V_[k,y]*A[b1,j1,k]-2*tk[k]*V_[k,x]*V_[k,y] for k in tk); good&=(t-w)%p==0; m+=1
    return m,good
def assemble(S):
    """The solutions of all pairs put together: {k: (coefficients of the numerators, of the pentagons)}, J_0 = O."""
    p=P0; bx=boxes(n)
    print("pairs (equations, unknowns, rank, solvable):",sorted(Counter(x[1:5] for x in S).items()))
    I=integrands(n); ix={i:a for a,i in enumerate(I)}; J={}; M={}
    for q,_,nu,rk,ok,OO,JJ,Q,*_ in S:
        for i,w in JJ.items(): J.setdefault(i,set()).add(w)
        for (i,j),w in OO.items(): M.setdefault(tuple(sorted((ix[i],ix[j]))),set()).add(w)
    print("J_k: coefficients",len(J),"of",len(I)*((r+1)//2-1),"; one value from all pairs:",sum(len(w-{None})==1 for w in J.values()),"; never determined:",sum(w=={None} for w in J.values()),"; contradictions:",sum(len(w-{None})>1 for w in J.values()))
    print("O_i O_j: entries",len(M),"; one value:",sum(len(w-{None})==1 for w in M.values()),"; never determined:",sum(w=={None} for w in M.values()),"; contradictions:",sum(len(w-{None})>1 for w in M.values()))
    m={q:next(iter(w-{None})) for q,w in M.items() if len(w-{None})==1}; get=lambda a,b: m.get((min(a,b),max(a,b))); name=lambda x: next((f"{a}/{b}" for b in (1,2,4,8) for a in range(-16,17) if (b*x-a)%p==0),str(x)); nz=[q for q,w in m.items() if w]
    print("values of O_i O_j",dict(Counter(name(w) for w in m.values())),"; nonzero only between odd entries:",all(I[a][1]==I[b][1]=="odd" for a,b in nz))
    sg=signs(); O=[None]*len(I); pn=pents(n)
    tri=next(((a,b,c) for a,b in nz if a!=b for c in range(len(I)) if c not in (a,b) and get(a,c) and get(b,c)),None)
    if tri:
        a,b,c=tri; sq=get(a,b)*get(a,c)*inv_(get(b,c),p)%p; x,ok=V(p).sqrt(np.array([sq],U)); O[a]=int(x[0]); print("O at",I[a],": square",name(sq),"a square mod p:",bool(ok[0])); go=bool(ok[0])
        while go:
            go=False
            for (a,b),w in m.items():
                for i,j in ((a,b),(b,a)):
                    if O[i] and O[j] is None: O[j]=w*inv_(O[i],p)%p; go=True
        print("O_i found",sum(o is not None for o in O),"of",len(I),"; all products reproduced:",all((O[a]*O[b]-w)%p==0 for (a,b),w in m.items()) if None not in O else None,"; not found:",[I[a] for a,o in enumerate(O) if o is None])
    def pentagons(odd):
        """The coefficients of the pentagons from the odd numbers at the boxes: (coefficients or None, rank, solvable)."""
        if all(w is None for w in odd.values()): return None,0,False
        A=np.array([[sg.get((t5,b),0)%p for t5 in pn]+[odd[b]] for b in bx if odd[b] is not None],U); E,pv=gr.ech(A,p); rk=sum(c<len(pn) for c in pv); return ([int(E[i,-1]) for i in range(rk)] if rk==len(pn) and len(pn) not in pv else None),rk,len(pn) not in pv
    res={}
    if None not in O: w,rk,ok=pentagons({i[0]:o for i,o in zip(I,O) if i[1]=="odd"}); res[0]=({i:o for i,o in zip(I,O) if i[1]!="odd"},w); print(f"O: pentagons rank {rk} of {len(pn)}, solvable {ok}; values",dict(Counter(map(name,w))) if w else None,"; on boxes",dict(Counter(name(o) for i,o in zip(I,O) if i[1]!="odd")))
    for k in range(1,(r+1)//2):
        j={i:next(iter(J[k,i]-{None}),None) if (k,i) in J and len(J[k,i]-{None})<2 else None for i in I}; w,rk,ok=pentagons({i[0]:x for i,x in j.items() if i[1]=="odd"}); res[k]=({i:x for i,x in j.items() if i[1]!="odd"},w)
        print(f"J_{k}: pentagons rank {rk} of {len(pn)}, solvable {ok}; numerators found {sum(x is not None for i,x in j.items() if i[1]!='odd')} of {sum(i[1]!='odd' for i in I)}")
    done=False
    if 0 in res and all(f[1] is not None and None not in f[0].values() for f in res.values()): m,done=check(res); print("factorised solution in all original equations:",m,done)
    return res,done
def compare(a):
    """The fixed L_k, k = 0..r, against the products of four trees at every cut of every box, in three random fermionic directions."""
    n,p,seed=a; r=n-4; v,Z,z,la,x,eta,ys,X,T,val,c0,L,sg=at_point(n,p,seed); rng=np.random.default_rng(seed); mi=lambda M,k: [det(M[list(S)]) for S in itertools.combinations(range(r),k)]; FX=pickle.load(open(f"fixed{n}_{p}.pkl","rb")); pn=pents(n); cnt=Counter()
    W={k:[mi(rng.integers(1,p,size=(r,k)).astype(object),k) for _ in range(3)] for k in range(1,r)}; ev=lambda k,terms: [sum(int(c)*pow(sum(int(a)*b for a,b in zip(m,w)),4,p) for c,m in terms)%p for w in W[k]]
    Y={k:np.array([ev(k,[(q[0][0],mi(q[1][:,:,0].astype(object).T,k))]) for q in X[k][0]],object) for k in X}; Tv={k:T[k].dot(Y[k])%p for k in X}; tw=originals([[cuts.F(int(w)) for w in l] for l in z],cuts.F); lam={0:1,r:1}
    for k in X: A=ev(k,[(s.v,mi(np.array([[w.v for w in l[4:]] for l in C],object).T,k)) for s,C in amplitude(tw,k,cuts.F)]); q={a*inv(b)%p for a,b in zip(Tv[k],A)}; assert len(q)==1; lam[k],=q
    Ar=int(mhvbar(v,Z)[0]); cuts.unit=np.eye(10,dtype=object); s4,=set(four_points(np.random.default_rng(5))); spinors(z,n,r)
    for b,j in val:
        S=sewn_terms(b,ys[b][j],x,la,eta,r); q=val[b,j]; num=lambda f: (sum(f[0][i]*w for i,w in q.items() if i[1]!="odd")+q[b,"odd"]*sum(sg[t,b]*w for t,w in zip(pn,f[1]) if (t,b) in sg))%p
        o=num(FX[0]); s0=s4*sum(c*pow(m[0],4,p) for c,m in S[0])%p; s1=s4*sum(c*pow(m[0],4,p) for c,m in S[r])*inv(Ar)%p; half=c0[b,j]*inv(2)
        cnt["k = 0 and r",f"with O {'+' if (half+o-s0)%p==0 and (half-o-s1)%p==0 else ''}{'-' if (half-o-s0)%p==0 and (half+o-s1)%p==0 else ''}"]+=1
        for k in X:
            J=0 if 2*k==r else num(FX[min(k,r-k)])*(1 if 2*k<r else -1); l_=(L[b,j,k].dot(Y[k])+J*Tv[k])%p; cnt[f"k = {k}",all((s4*inv(lam[r-k])*a-c)%p==0 for a,c in zip(ev(k,S[k]),l_))]+=1
    return cnt
if __name__=="__main__" and "compare" in sys.argv:
    n,p,N,procs=map(int,sys.argv[1:5]); DATA=load(n,p)
    with Pool(procs) as po: c=sum(po.map(compare,[(n,p,300+i) for i in range(N)],chunksize=1),Counter())
    print(f"n={n} p={p}: fixed one-loop amplitudes against products of four trees, {N} points, {len(boxes(n))} boxes x 2 solutions"); [print("  ",*q,m) for q,m in sorted(c.items(),key=str)]; sys.exit()
if __name__=="__main__":
    n,p,N,procs=map(int,sys.argv[1:5]); r=n-4; P0=p; t0=time.time(); opt=dict(a.split("=") for a in sys.argv[5:]); CTRL=None if "control" not in opt else int(opt["control"])
    if CTRL is not None:
        G=load_fgraphs(n-2); e,m,c,*w=G[CTRL]; G[CTRL]=(e,m,c+1,*w); twofree.load_fgraphs=lambda L: G; print("CONTROL: graph",CTRL,"coefficient",c,"->",c+1)
    TERMS=two_point_terms(n); DATA=load(n,p); bx=boxes(n); cr=[(b,c) for i,b in enumerate(bx) for c in bx[i:] if not planar(b,c,n) and not planar(c,b,n)]; g=np.random.default_rng(5)
    if "pairs" in opt: PAIRS=sorted(set([next(q for q in (cr[i] for i in g.permutation(len(cr))) if b in q) for b in bx]+[cr[i] for i in g.permutation(len(cr))[:int(opt["pairs"])]]))
    else: PAIRS=cr
    print(f"n={n} p={p}: terms {len(TERMS[0])}, crossing pairs {len(cr)} of {len(bx)*(len(bx)+1)//2}, used {len(PAIRS)}, points {N} {time.time()-t0:.0f}s",flush=True)
    with Pool(procs) as po: DAT=po.map(sample,[(n,p,900+i) for i in range(N)],chunksize=1)
    print(f"evaluated {time.time()-t0:.0f}s",flush=True)
    with Pool(procs) as po: S=po.map(one_pair,PAIRS,chunksize=1)
    res,done=assemble(S)
    if CTRL is None and not done: sys.exit("no complete solution: nothing saved")
    if CTRL is None: pickle.dump(res,open(f"fixed{n}_{p}.pkl","wb"))
    print(f"{time.time()-t0:.0f}s")
