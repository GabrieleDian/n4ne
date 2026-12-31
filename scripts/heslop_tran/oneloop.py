"""One loop: A_r H^(1) = sum_k L_k T_{r-k}, with H^(1) = lim_{n-gon} xi^(n) F^(n-3) (one free point l) and L_k unknown.

At fixed external z the integrands are a combination of the C(n,4) boxes 1/(x_al x_bl x_cl x_dl) and C(n-1,4) parity-odd pentagons
eps(a,b,c,d,e,l)/(x_al ... x_el) (those containing x_0). So the problem splits: one linear system in z for every box and every pentagon.
Ansatz for L_k: (rational Yangian invariant) x (box with a numerator x_ab x_cd, or pentagon). At n = 8, k = 2 the boxes (1,3,5,7) and
(0,2,4,6) also carry sqrt(Delta) (Y_+ - Y_-) of their four-mass cell. usage: n p procs [nosqrt | control=<graph>]   (needs recovered{n}_{p}.npz: the trees
found by global_solve.py from the correlator, not the BCFW ones)"""
import sys, time, itertools, numpy as np
from multiprocessing import Pool
from products import basis
from cells import *
from cells import solve as solve_cell
from pairs import minors, pair
from vec import det0
from n4ne.lightlike import load_fgraphs, hamiltonian_cycles
import modrank as gr

def free_point_terms(n,graphs=None):
    """[(c, {(a,b): exponent})], labels 0..n-1 on the polygon and n = l; xi^(n) included, polygon edges cancelled."""
    out=[]
    for e,num,c,*_ in (graphs or load_fgraphs(n-3)):
        adj=[set() for _ in range(n+1)]; seen={}
        for u,w in e:
            if (u,w) not in num: adj[u].add(w); adj[w].add(u)
        for q in range(n+1):
            rest=[x for x in range(n+1) if x!=q]; ix={x:i for i,x in enumerate(rest)}
            for cyc in hamiltonian_cycles(n,[{ix[w] for w in adj[x] if w!=q} for x in rest]):
                for st in range(n):
                    for d in (1,-1):
                        lab={q:n}
                        for i in range(n): lab[rest[cyc[(st+d*i)%n]]]=i
                        t={}
                        for u,w in e: k=tuple(sorted((lab[u],lab[w]))); t[k]=t.get(k,0)-1
                        for (u,w),m in num.items(): k=tuple(sorted((lab[u],lab[w]))); t[k]=t.get(k,0)+m
                        seen[tuple(sorted(t.items()))]=t
        for t in seen.values():
            t=dict(t)
            for a in range(n):
                for d in (1,2): b=(a+d)%n; k=(min(a,b),max(a,b)); t[k]=t.get(k,0)+1
            t={k:x for k,x in t.items() if x}
            if any((k[1]-k[0])%n in (1,n-1) for k in t if k[1]<n): raise AssertionError("polygon edge left")
            out.append((c,t))
    return out

def boxes(n): return list(itertools.combinations(range(n),4))
def pents(n): return [(0,)+c for c in itertools.combinations(range(1,n),4)]
def numerators(n,b):
    near=lambda x,y:(x-y)%n in (0,1,n-1); a,b_,c,d=b
    return [q for q in (((a,b_),(c,d)),((a,c),(b_,d)),((a,d),(b_,c))) if not any(near(*e) for e in q)]

def integrand_coefficients(v,z,rng,T):
    """At each of the N points z (n,4,N): the coefficients (len(T), boxes + pentagons, N) of the functions T (lists of terms, as from
    free_point_terms) on boxes and odd pentagons; and the function x_ij^2."""
    n,_,N=z.shape; p=v.pi
    nb=len(boxes(n)); npn=len(pents(n)); M=nb+npn+6
    l=rng.integers(1,p,size=(2,4,N,M)).astype(U); zz=np.broadcast_to(z[...,None],z.shape+(M,))
    X={}; X_=lambda i,j: X[(min(i,j),max(i,j))]
    for i in range(n):
        for j in range(i+1,n): X[(i,j)]=det0(np.stack([z[(i-1)%n],z[i],z[(j-1)%n],z[j]]),p)
        X[(i,n)]=det0(np.stack([zz[(i-1)%n],zz[i],l[0],l[1]]),p)
    pwv={}
    def P(k,e):
        if (k,e) not in pwv: pwv[(k,e)]=v.pw(X[k] if e>0 else v.inv(X[k]),abs(e))
        return pwv[(k,e)]
    H=np.zeros((len(T),N,M),U)
    for g,Tg in enumerate(T):
        groups={}                                                       # factor the l-dependence
        for c,q in Tg: groups.setdefault(tuple(sorted((k,e) for k,e in q.items() if k[1]==n)),[]).append((c,[(k,e) for k,e in q.items() if k[1]<n]))
        for lk,lst in groups.items():
            s=np.zeros(N,U)
            for c,ex in lst:
                w=np.full(N,c.numerator%p*pow(c.denominator,-1,p)%p,U)
                for k,e in ex: w=w*P(k,e)%v.p
                s=(s+w)%v.p
            w=np.broadcast_to(s[:,None],(N,M)).copy()
            for k,e in lk: w=w*P(k,e)%v.p
            H[g]=(H[g]+w)%v.p
    # functions of l
    inv=[P((i,n),-1) for i in range(n)]
    pl=lambda x,y: np.stack([v.sub(x[i]*y[j]%v.p,x[j]*y[i]%v.p) for i,j in itertools.combinations(range(4),2)])
    six=[np.broadcast_to(pl(z[(i-1)%n],z[i])[...,None],(6,N,M)) for i in range(n)]+[pl(l[0],l[1])]
    fun=[]
    for b in boxes(n): fun.append(inv[b[0]]*inv[b[1]]%v.p*inv[b[2]]%v.p*inv[b[3]]%v.p)
    for b in pents(n): fun.append(det0(np.stack([six[i] for i in b]+[six[n]]),p)*(inv[b[0]]*inv[b[1]]%v.p*inv[b[2]]%v.p*inv[b[3]]%v.p*inv[b[4]]%v.p)%v.p)
    fun=np.array(fun,U); h=np.zeros((len(T),nb+npn,N),U)
    for q in range(N):
        E,pv=gr.ech(np.concatenate([fun[:,q].T,H[:,q].T],1),p)
        if pv!=list(range(nb+npn)): raise RuntimeError(f"H^(1) is not a combination of boxes and odd pentagons, or they are dependent {len(pv)}")
        h[:,:,q]=E[:nb+npn,nb+npn:].T
    return h,X_
def mhvbar(v,z):
    """A_{n,n-4} in the gauge D (identity in the last n-4 columns)."""
    n,_,N=z.shape; p=v.pi; r=n-4
    D=dual(v,z); s=np.ones(N,U)
    for i in range(n): s=s*det0(D[:,sorted((i+q)%n for q in range(r))],p)%v.p
    return v.inv(s*v.pw(det0(z[:4],p),r)%v.p)                           # A_{n,n-4} in the gauge D
def sample(a):
    """batch(), with the batch replaced if a determinant vanishes mod p at one of its random points."""
    for q in range(4):
        try: return batch(a[:2]+(a[2]+10**6*q,)+a[3:])
        except ZeroDivisionError: print("batch",a[2],"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
def batch(a):
    """One batch of external points: per point the coefficients of H^(1) A_r on boxes + pentagons, and all columns in z."""
    n,p,seed,N,T,B,t,sq=a; v=V(p); rng=np.random.default_rng(seed); r=n-4
    z=points(v,n,N,rng) if sq else rng.integers(1,p,size=(n,4,N)).astype(U)
    h,X_=integrand_coefficients(v,z,rng,[T]); Ar=mhvbar(v,z); h=h[0]*Ar%v.p
    m={}
    for k in B:
        I=invariants(v,z,k,B[k])[0]; m[k]=minors(p,np.array([x[0][1] for _,x in I],U),np.array([x[0][0] for _,x in I],U))
    cols={0:Ar[None]}
    for k in B:
        w=pair(p,m[k],m[r-k],r); y=np.zeros((w.shape[0],N),U)
        for j,c in enumerate(t[r-k]):
            if c: y=(y+w[:,j]*U(int(c)%p))%v.p
        cols[k]=y
    odd=[]
    if sq:
        for f in FOURMASS8:
            I=invariants(v,z,2,[f])[0][0][1]; root=solve_cell.root*v.pw(det0(z[:4],p),2)%v.p
            mm=minors(p,np.array([x[1] for x in I],U),np.array([x[0] for x in I],U)); w=pair(p,mm,m[2],r); y=np.zeros((2,N),U)
            for j,c in enumerate(t[2]):
                if c: y=(y+w[:,j]*U(int(c)%p))%v.p
            odd.append(v.sub(y[0],y[1])*root%v.p)
            # check: root^2 is the discriminant of the box on the four lines (z_{i-1} z_i) shared by the parallel pairs
            q=[(i+1)%8 for i in range(8) if f[i]==i+1]; a_,b_,c_=X_(q[0],q[2])*X_(q[1],q[3])%v.p,X_(q[0],q[1])*X_(q[2],q[3])%v.p,X_(q[0],q[3])*X_(q[1],q[2])%v.p
            e=v.sub(v.sub(a_,b_),c_); assert np.array_equal(root*root%v.p,v.sub(e*e%v.p,b_*c_%v.p*U(4)%v.p)),"discriminant"
    nums={}
    for b in boxes(n):
        for e in numerators(n,b): nums[(b,e)]=X_(*e[0])*X_(*e[1])%v.p
    return h,np.concatenate([cols[k] for k in sorted(cols)]),nums,odd

if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); procs=int(sys.argv[3]); usesq=n==8 and "nosqrt" not in sys.argv; t0=time.time(); r=n-4; v=V(p)
    d=np.load(f"recovered{n}_{p}.npz"); t={k:d[f"t{k}"] for k in range(1,r)}; B=basis(n,p); G=load_fgraphs(n-3); g=[int(a[8:]) for a in sys.argv if a.startswith("control=")]
    if g: e,m,c,*q=G[g[0]]; G[g[0]]=(e,m,c+1,*q); print("CONTROL: graph",g[0],"coefficient",c,"->",c+1)
    T=free_point_terms(n,G)
    size=[1]+[len(B[k]) for k in range(1,r)]; nc=sum(size); bx=boxes(n); pn=pents(n); ni={b:numerators(n,b) for b in bx}
    N=max(len(x) for x in ni.values())*nc+40; ch=20
    print(f"n={n} p={p}: terms in the limit {len(T)}, boxes {len(bx)}, numerators {sum(map(len,ni.values()))}, pentagons {len(pn)}, invariants per sector {size+[1]}, points {N}",flush=True)
    with Pool(procs) as po: R=po.map(sample,[(n,p,40000+i,ch,T,B,t,n==8) for i in range(-(-N//ch))],chunksize=1)
    h=np.concatenate([x[0] for x in R],1); C=np.concatenate([x[1] for x in R],1); print(f"evaluated {time.time()-t0:.0f}s",flush=True)
    from collections import Counter
    tot=0; bad=[]; rep=Counter(); sols={}; part={}; sqb={}
    if n==8:
        for i,f in enumerate(FOURMASS8): sqb[tuple(sorted((j+1)%8 for j in range(8) if f[j]==j+1))]=i
    for i,b in enumerate(bx+pn):
        if i<len(bx):
            A=np.concatenate([C*np.concatenate([x[2][(b,e)] for x in R])%v.p for e in ni[b]]); lab=[(k,e,j) for e in ni[b] for k in range(r) for j in range(size[k])]
            if usesq and b in sqb: A=np.concatenate([A,np.concatenate([x[3][sqb[b]] for x in R])[None]]); lab.append(("sqrt",None,0))
            J=len(ni[b])
        else: A=C; lab=[(k,"odd",j) for k in range(r) for j in range(size[k])]; J=1
        E,pv=gr.ech(np.concatenate([A,h[i][None]]).T,p); ok=len(A) not in pv; rk=sum(c<len(A) for c in pv)
        ker=len(A)-rk+J; exp=J*((r+1)//2) ; tot+=ker                # + J: the anti-MHV column is the MHV one (the k = 0, r ambiguity)
        rep[("box" if i<len(bx) else "pentagon",J,len(A),ok,ker,exp)]+=1
        if not ok: bad.append(b)
        if ok:                                                       # the coefficients fixed individually
            fr=[c for c in range(len(A)) if c not in pv]
            for q,l in enumerate(lab): sols[(b,)+l]=int(E[pv.index(q),-1]) if q in pv and not E[pv.index(q),fr].any() else None
            for q,l in enumerate(lab): part[(b,)+l]=int(E[pv.index(q),-1]) if q in pv else 0
        if ("sqrt",None,0) in lab and ok:
            q=lab.index(("sqrt",None,0)); x=int(E[pv.index(q),-1]) if q in pv and not E[pv.index(q),[c for c in range(len(A)) if c not in pv]].any() else None
            print("four-mass box",b,": coefficient of sqrt(Delta)(Y+ - Y-) fixed to",x if x is None or x<p//2 else x-p,"; twice it, mod p:",None if x is None else (2*x+5)%p-5)
    for k,c in sorted(rep.items()): print(f"  {c} x {k[0]}: numerators {k[1]}, unknowns {k[2]}, solvable {k[3]}, free {k[4]} (expected {k[5]})")
    print("no solution for:",bad,"; total free coefficients",tot,"; expected",(sum(map(len,ni.values()))+len(pn))*((r+1)//2),f"{time.time()-t0:.0f}s")

    if not g:                                                        # coefficients fixed individually, -1 = not fixed; and the solution with the free ones = 0
        q=sorted(sols,key=str); np.savez_compressed(f"oneloop{n}_{p}{'' if usesq or n!=8 else '_nosqrt'}.npz",labels=np.array([str(x) for x in q]),values=np.array([-1 if sols[x] is None else sols[x] for x in q]),particular=np.array([part[x] for x in q]))
    if n%2==0 and not bad:
        k=r//2; mid=[q for q in sols if q[1]==k]; half=(p+1)//2; near=lambda x:min(range(-12,13),key=lambda a:(a*half-x)%p!=0) if any((a*half-x)%p==0 for a in range(-12,13)) else "other"
        print(f"L_{k}: {len(mid)} coefficients, undetermined {sum(sols[q] is None for q in mid)}; values",{f"{a}/2" if a!="other" else a:c for a,c in sorted(Counter(near(sols[q]) for q in mid if sols[q] is not None and q[2]!="odd").items(),key=str)},"(boxes), pentagons",len({sols[q] for q in mid if q[2]=="odd"}),"distinct values")
        good=[]
        for a in range(n):                                           # l -> x_a: the boxes (a-1,a,a+1,d) must add up to the tree
            x=[0]*size[k]
            for d_ in range(n):
                b=tuple(sorted({(a-1)%n,a,(a+1)%n,d_}))
                if len(b)==4:
                    for j in range(size[k]): x[j]+=sols[(b,k,ni[b][0],j)]
            good.append(all((u-int(w))%p==0 for u,w in zip(x,t[k])))
        print(f"infrared limit l -> x_a gives the tree A_{k} for a = 0..{n-1}:",good)
