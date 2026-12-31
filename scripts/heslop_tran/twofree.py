"""The n-gon limit H^(2) of F^(n-2) with two free points l1, l2, on the cuts where l1 lies on the box b1 and l2 on the box b2.

A_r H^(2) = sum_k M_k(l1,l2) T_{r-k} + sum_k L_k(l1) L_{r-k}(l2), M = two-loop, L = one-loop, T = tree. A planar two-loop integrand has poles at b1 in l1 and
at b2 in l2 only if b1 lies in one of the arcs [e_i, e_{i+1}] of b2. For all other ("crossing") pairs M drops out and
    A_r Res H^(2)(y1,y2) = sum_k L_k(y1) L_{r-k}(y2).
Res = the coefficient of the eight external poles; where x_12^2 = 0 at (y1,y2), the terms with a pole there are left out (tab gives 0).
usage: n p points procs   (this identity with L_k = products of four trees, on all pairs; no fit enters)"""
import sys, itertools, time
import cuts
from cuts import *
from n4ne.lightlike import load_fgraphs, hamiltonian_cycles
def two_point_terms(n):
    """[(c, exponents over PAIRS(n))], labels 0..n-1 on the polygon, n and n+1 free; xi^(n) included."""
    P={q:i for i,q in enumerate(itertools.combinations(range(n+2),2))}; out=[]
    for e,num,c,*_ in load_fgraphs(n-2):
        adj=[set() for _ in range(n+2)]; seen=set()
        for u,w in e:
            if (u,w) not in num: adj[u].add(w); adj[w].add(u)
        ed=[(u,w,-1) for u,w in e]+[(u,w,m) for (u,w),m in num.items()]
        for q1,q2 in itertools.combinations(range(n+2),2):
            rest=[x for x in range(n+2) if x not in (q1,q2)]; ix={x:i for i,x in enumerate(rest)}
            for cyc in hamiltonian_cycles(n,[{ix[w] for w in adj[x] if w in ix} for x in rest]):
                for st in range(n):
                    for d in (1,-1):
                        for f1,f2 in ((q1,q2),(q2,q1)):
                            lab={f1:n,f2:n+1}
                            for i in range(n): lab[rest[cyc[(st+d*i)%n]]]=i
                            t=[0]*len(P)
                            for u,w,m in ed: t[P[tuple(sorted((lab[u],lab[w])))]]+=m
                            seen.add(tuple(t))
        for t in seen: out.append((c,t))
    xi=np.zeros(len(P),int)
    for a in range(n):
        for d in (1,2): xi[P[tuple(sorted((a,(a+d)%n)))]]+=1
    E=np.array([t for _,t in out],int)+xi; assert not any(E[:,P[tuple(sorted((a,(a+1)%n)))]].any() for a in range(n)); return [c for c,_ in out],E.astype(np.int8),P
def planar(b1,b2,n):
    """b1 in one closed arc of b2 (or the other way round, which is the same)."""
    return any(all((x-b2[i])%n<=(b2[(i+1)%4]-b2[i])%n for x in b1) for i in range(4))
OFF=8                                                                  # exponents -8 .. 15
class Cut:
    """All residues of H^(2) at one external point z (n,4 object)."""
    def __init__(s,n,p,terms,x,ys):
        """ys = {box: its cut solutions}"""
        c,E,P=terms; s.p=p; s.n=n; s.E=E; s.P=P; s.x=x; q=U(p); w=np.array([a.numerator*pow(a.denominator,-1,p)%p for a in c],U)
        s.tab=lambda X: np.array([pow(X,e%(p-1),p) if X or e>=0 else 0 for e in range(-OFF,2*OFF)],U)
        for (a,b),i in P.items():
            if b<n and E[:,i].any(): w=w*s.tab(int(br(*(x[a]-x[b]))))[E[:,i]+OFF]%q
        s.w=w; s.ys=ys; s.v={(b,j):[s.tab(int(br(*(x[a]-y)))) for a in range(n)] for b in ys for j,y in enumerate(ys[b])}; assert E.min()>=-OFF and E.max()<2*OFF; s.poles=[(E[:,[P[(a,n+f)] for a in range(n)]]<0) for f in (0,1)]
        assert (E[:,[P[(a,n+f)] for a in range(n) for f in (0,1)]]>=-1).all()
    def sel(s,b1,b2): return np.nonzero(s.poles[0][:,list(b1)].all(1)&s.poles[1][:,list(b2)].all(1))[0]
    def residue(s,b1,j1,b2,j2):
        t=s.sel(b1,b2); q=U(s.p); w=s.w[t]; n=s.n; E=s.E[t]
        for f,b,j in ((0,b1,j1),(1,b2,j2)):
            for a in range(n):
                if a not in b: w=w*s.v[b,j][a][E[:,s.P[(a,n+f)]]+OFF]%q
        w=w*s.tab(int(br(*(s.ys[b1][j1]-s.ys[b2][j2]))))[E[:,s.P[(n,n+1)]]+OFF]%q
        return int(w.sum())%s.p,len(t)
def spinors(z,n,r):
    """Region momenta and fermionic data in the gauge of cells.dual, as in cuts.py; units: 0-5 as there, 6.. the last r external twistors."""
    p=cuts.p; unit=cuts.unit=np.eye(6+r,dtype=object); la=z[:,:2]; x=regions(la,z[:,2:]); th=regions(la,np.vstack((np.zeros((4,6+r),object),unit[6:])))
    eta=np.array([(th[(i+1)%n]-th[i])[1]*inv(la[i,0])%p for i in range(n)]); eta[0,4]=eta[1,5]=1; return la,x,eta
def sewn_terms(b,y,x,la,eta,r):
    """{k: [(c, minors of the k fermionic rows)]}: the product of the four trees, sum c det(minors . )^4."""
    p=cuts.p; pref=PT(la)*inv(br(la[0],la[1]))**4%p; out={k:[] for k in range(r+1)}
    for t in itertools.product(*[corner(i,b[(q+1)%4],q,y,x,la,eta,r) for q,i in enumerate(b)]):
        k=sum(a[0] for a in t)+2
        if not 0<=k<=r: continue
        M=np.vstack([a[2] for a in t]); out[k].append((pref*prod(a[1] for a in t)%p,[det(M[:,[*range(6),*(6+i for i in S)]]) for S in itertools.combinations(range(r),k)]))
    return out
def pairing(A,B,k,r,p):
    """sum c c' det(X|X')^4 for the products of two such sums, k + (r-k) rows."""
    S=list(itertools.combinations(range(r),k)); ix={q:i for i,q in enumerate(itertools.combinations(range(r),r-k))}; j=[ix[tuple(a for a in range(r) if a not in q)] for q in S]; sg=[(-1)**(sum(q)-k*(k-1)//2) for q in S]; t=0
    for c,m in A:
        for d,w in B: t+=c*d*pow(sum(g*a*w[i] for g,a,i in zip(sg,m,j)),4,p)
    return t%p
def external(n,p,seed):
    v=V(p); z=points(v,n,1,np.random.default_rng(seed)); return v,z,z[:,:,0].astype(object)
def job(a):
    n,p,seed,part,parts=a; r=n-4; cuts.p=p; cuts.F=GF(p); v,Z,z=external(n,p,seed); la,x,eta=spinors(z,n,r); ys={b:cut_points(b,x) for b in boxes(n)}; C=Cut(n,p,TERMS,x,ys); Ar=int(mhvbar(v,Z)[0]); S={}; cnt=Counter(); q=[(b,c) for i,b in enumerate(ys) for c in list(ys)[i:]]
    for b1,b2 in q[part::parts]:
        for j1 in range(len(ys[b1])):
            for j2 in range(len(ys[b2])):
                if (b1,j1)==(b2,j2): continue
                for b,j in ((b1,j1),(b2,j2)):
                    if (b,j) not in S: S[b,j]=sewn_terms(b,ys[b][j],x,la,eta,r)
                R,m=C.residue(b1,j1,b2,j2); s=sum(pairing(S[b1,j1][k],S[b2,j2][r-k],k,r,p) for k in range(r+1))%p
                cnt["planar" if planar(b1,b2,n) or planar(b2,b1,n) else "crossing","agrees" if R*Ar%p==s else "differs","zero" if s==0 else "nonzero"]+=1
    return cnt
if __name__=="__main__":
    n,p,N,procs=map(int,sys.argv[1:5]); t0=time.time(); TERMS=two_point_terms(n); print(f"n={n} p={p}: terms {len(TERMS[0])}, {time.time()-t0:.0f}s",flush=True)
    with Pool(procs) as po: c=sum(po.map(job,[(n,p,70+i,a,4*procs) for i in range(N) for a in range(4*procs)],chunksize=1),Counter())
    for q,m in sorted(c.items()): print(" ",*q,m)
    print(f"{time.time()-t0:.0f}s")
