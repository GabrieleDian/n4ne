"""Leading singularities of the two-loop amplitudes M_k from F^(n-2), with the trees from F^(n-4) and the one-loop amplitudes fixed by fix_oneloop.py.

A_r Res H^(2) - sum_k L_k(y1) L_(r-k)(y2) = sum_k Res M_k T_(r-k) at a planar pair of cuts. Divided by the two Jacobians the residue of M_k is a constant
combination of Yangian invariants: one linear system in the external point, the same matrix for all cuts. Two kinds of cut:
  A: l1 on the box b1, l2 on the box b2, b2 in one closed arc of b1 (no pole at x_12);
  B: l1 on the box b1, x_12 = 0, l2 on three points e, f, g of one closed arc of b1 (here the L L term is absent).
The two solutions of a cut are told apart by the sign of the Jacobian J = +- (u - v) (or +- sqrt(Delta) as in cells.solve for a four-mass box).
Expected freedom: M_k -> M_k + T_k K_k, K_(r-k) = -K_k. The Jacobian is taken with the same sign on both
solutions of a cut, so the results are the oriented residues up to (-1)^(j1+j2). usage: n p points procs [control=<graph>]   (in the directory of fix_oneloop.py)"""
import fix_oneloop
from fix_oneloop import *
def dist(X,Y): return int(br(*(X-Y)))
def jac(a,b,c,d,root=None):
    """u - v - w for four points of which u v w-products make the discriminant a square; None if it is not (v w != 0) and no root is given."""
    p=cuts.p; u,v_,w=dist(a,c)*dist(b,d)%p,dist(a,b)*dist(c,d)%p,dist(a,d)*dist(b,c)%p
    return (u-v_-w)%p if v_*w%p==0 else root
def solutions(pts):
    """The two solutions y of x_iy^2 = 0 for four points (matrices), [] if irrational or degenerate."""
    p=cuts.p; M=np.array([[x[1,1],-x[1,0],-x[0,1],x[0,0],br(*x)] for x in pts],object); M=(M[1:]-M[:1])%p; C=M[:,:3]
    if not det(C): return None
    iv=inv(det(C)); q=lambda y: [det(np.column_stack([y if j==i else C[:,j] for j in range(3)]))*iv%p for i in range(3)]
    a=np.array([*q(M[:,4]),0],object).reshape(2,2); d=np.array([*q(-M[:,3]),1],object).reshape(2,2); f=dist(a,pts[0]); h=br(*d)%p; g=(dist((a+d)%p,pts[0])-f-h)%p; D=(g*g-4*f*h)%p; t=pow(int(D),(p+1)//4,p)
    if not h: return None
    return [(a+d*((s-g)*inv(2*h)%p))%p for s in (t,-t)] if t and t*t%p==D else []
def odd_sign(pts,u6,y):
    """ratio (residue of an odd pentagon with the four points and a reference point) / J: +-1 up to a constant, tells the two solutions apart."""
    return det([pluecker(q) for q in pts]+[pluecker(u6),pluecker(y)])*inv(dist(u6,y))%cuts.p
def triples(b,n):
    """(e,f,g) in cyclic order in a closed arc of b."""
    out=[]
    for i in range(4):
        a,l=b[i],(b[(i+1)%4]-b[i])%n; out+=[tuple((a+q)%n for q in t) for t in itertools.combinations(range(l+1),3)]
    return out
def point(a):
    n,p,seed=a; r=n-4; v,Z,z,la,x,eta,ys,X,T,val,c0,L,sg=at_point(n,p,seed); B=DATA[0]; Ar=int(mhvbar(v,Z)[0]); FX=FIXED; pn=pents(n); C=Cut(n,p,TERMS,x,ys)
    P={k:pair(p,*[minors(p,np.array([q[1] for q in X[l][0]],U),np.array([q[0] for q in X[l][0]],U)) for l in (k,r-k)],r)[:,:,0].astype(object) for k in B}
    num=lambda f,b,j: (sum(f[0][i]*w for i,w in val[b,j].items() if i[1]!="odd")+val[b,j][b,"odd"]*sum(sg[t,b]*w for t,w in zip(pn,f[1]) if (t,b) in sg))%p
    M0={q:(c0[q]*inv(2)+num(FX[0],*q))%p for q in val}; F={}                                              # L_0; L_r = (c0 - L_0) T_r
    for q in val:
        for k in B: F[q,k]=(L[q[0],q[1],k]+(0 if 2*k==r else num(FX[min(k,r-k)],*q)*(1 if 2*k<r else -1))*T[k])%p
    col=np.concatenate([[Ar]]+[P[k].dot(T[r-k])%p for k in B]); rows={}; und=Counter(); ref=np.array([[3,1],[4,15]],object)      # a fixed reference point
    def ordered(pts,sol,rt=None):
        J=jac(*pts,rt)
        if J is None: return None
        s=[odd_sign(pts,ref,y)*inv(J)%p for y in sol]; assert (s[0]+s[1])%p==0; return s,J
    K0=None; lab={}
    for b in ys:
        pts=[x[i] for i in b]; rt=None
        if n==8 and jac(*pts) is None: solve_cell(v,FOURMASS8[[tuple(sorted((j+1)%8 for j in range(8) if f[j]==j+1)) for f in FOURMASS8].index(b)],dual(v,Z)); rt=int(solve_cell.root[0])*det(z[:4])**2*inv(prod(br(la[i-1],la[i]) for i in b))%p
        s,J=ordered(pts,ys[b],rt); K0=min(s) if K0 is None else K0
        if s[0] not in (K0,p-K0): raise RuntimeError("normalisation of the Jacobian")
        for j in (0,1): lab[b,j]=(0 if s[j]==K0 else 1,J)                                     # branch, Jacobian with sign + for branch 0
    PL={}
    for b1 in ys:
        for b2 in ys:
            if b1<b2 and planar(b2,b1,n) or b1<b2 and planar(b1,b2,n):
                for j1 in (0,1):
                    for j2 in (0,1):
                        R=C.residue(b1,j1,b2,j2)[0]*Ar-(M0[b1,j1]*(c0[b2,j2]-M0[b2,j2])+M0[b2,j2]*(c0[b1,j1]-M0[b1,j1]))*Ar
                        for k in B:
                            if (b2,j2,k) not in PL: PL[b2,j2,k]=P[k].dot(F[(b2,j2),r-k])%p
                            R-=int(F[(b1,j1),k].dot(PL[b2,j2,k]))
                        rows["A",b1,lab[b1,j1][0],b2,lab[b2,j2][0]]=R*inv(lab[b1,j1][1]*lab[b2,j2][1])%p
    # B
    n1,E,Pi=C.n,C.E,C.P; X12=E[:,Pi[(n,n+1)]]
    for b1 in ys:
        for t3 in triples(b1,n):
            sel=np.nonzero(C.poles[0][:,list(b1)].all(1)&C.poles[1][:,list(t3)].all(1)&(X12<0))[0]
            if not len(sel): und["B: no term"]+=1; continue
            for j1 in (0,1):
                y1=ys[b1][j1]; pts=[x[i] for i in t3]+[y1]; Y=solutions(pts)
                if not Y or jac(*pts) is None: und["B: irrational or degenerate",tuple(sorted((t3[(i+1)%3]-t3[i])%n for i in range(3)))]+=1; continue
                o,J=ordered(pts,Y); assert o[0] in (K0,p-K0)
                for y2,s in zip(Y,o):
                    for a in range(n):                                                       # the residue is that of the eight chosen poles: no term has a further one there
                        if a not in t3 and dist(x[a],y2)==0: assert (E[sel,Pi[(a,n+1)]]>=0).all(),"further pole"; und["B: a further x_2a vanishes, no pole"]+=1
                    w=C.w[sel]; q=U(p)
                    for a in range(n):
                        if a not in b1: w=w*C.v[b1,j1][a][E[sel,Pi[(a,n)]]+OFF]%q
                        if a not in t3: w=w*C.tab(dist(x[a],y2))[E[sel,Pi[(a,n+1)]]+OFF]%q
                    if (X12[sel]<-1).any(): raise RuntimeError("double pole")
                    rows["B",b1,lab[b1,j1][0],t3,0 if s==K0 else 1]=int(w.sum())%p*Ar*inv(lab[b1,j1][1]*J)%p
    return col,rows,und
if __name__=="__main__":
    n,p,N,procs=map(int,sys.argv[1:5]); r=n-4; t0=time.time(); g=[int(a[8:]) for a in sys.argv if a.startswith("control=")]
    if g: G=load_fgraphs(n-2); e,m,c,*w=G[g[0]]; G[g[0]]=(e,m,c+1,*w); twofree.load_fgraphs=lambda L: G; print("CONTROL: graph",g[0],"coefficient",c,"->",c+1)
    fix_oneloop.TERMS=TERMS=two_point_terms(n); fix_oneloop.DATA=DATA=load(n,p); FIXED=pickle.load(open(f"fixed{n}_{p}.pkl","rb"))
    with Pool(procs) as po: R=po.map(point,[(n,p,5000+i) for i in range(N)],chunksize=1)
    keys=sorted(set.intersection(*[set(x[1]) for x in R]),key=str); print(f"n={n} p={p}: {N} points, cuts",dict(Counter(k[0] for k in keys)),"; not at all points",len(set.union(*[set(x[1]) for x in R]))-len(keys),"; at the first point",dict(R[0][2]),f"{time.time()-t0:.0f}s",flush=True)
    M=np.array([list(x[0])+[x[1][k] for k in keys] for x in R],U); nc=len(R[0][0]); E,pv=gr.ech(M,p); rk=sum(c<nc for c in pv); ok=[nc+i not in pv and not E[rk:,nc+i].any() for i in range(len(keys))]
    print(f"unknowns {nc}, rank {rk}; solvable:",dict(Counter((k[0],o) for k,o in zip(keys,ok))),"; zero right-hand side",dict(Counter(k[0] for i,k in enumerate(keys) if not M[:,nc+i].any())))
    name=lambda x: next((f"{a}/{b}" for b in (1,2,4,8) for a in range(-16,17) if (b*x-a)%p==0),"other"); print("coefficients",dict(Counter(name(int(E[i,nc+j])) for j,o in enumerate(ok) if o for i in range(rk)))); print("without solution:",[k for k,o in zip(keys,ok) if not o][:6]); print(f"{time.time()-t0:.0f}s")
    if not g: pickle.dump((keys,ok,E[:rk,nc:],pv[:rk]),open(f"twoloop_ls{n}_{p}.pkl","wb"))
