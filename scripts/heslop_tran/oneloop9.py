"""One loop at n = 9 from F^(6): A_5 H^(1) = sum_{k=0}^{5} L_k T_{5-k}, box by box and pentagon by pentagon as in oneloop.py.

The trees T_k are the cyclic ones recovered from F^(5) by cyc.py (not the BCFW ones); the L_k are not assumed cyclic. Ansatz for L_k: rational
invariant x (box with a numerator, or odd pentagon), and for the nine four-mass boxes also sqrt(Delta)(Y_+ - Y_-) for k = 2 and its parity
image for k = 3. The four-mass box without z_m has the four lines (m+1,m+2), ..., (m+7,m+8).
Controls in the same run: every f-graph coefficient of F^(6) changed by 1, and the four-mass boxes without one or both of the new elements.
usage: p procs   (in a directory with cyc9_{p}.npz and cycB9_{p}.pkl)"""
import sys, time, pickle, os
from fractions import Fraction
from oneloop import *
from cyc import orbit_sum, kind
from cells_k2 import inv2, inv3, dualD
from n4ne.positroid import perm_of_matrix
from lin9 import base
n,r=9,5
def tree_vectors(p):
    """{k: (orbit representatives, coefficients)} from the rank-one matrices of cyc.py; the scale of A_1 and A_2 is a convention."""
    d=np.load(f"cyc9_{p}.npz"); B=pickle.load(open(f"cycB9_{p}.pkl","rb")); A=d["A"].astype(U); nc=A.shape[1]
    E,pv=gr.ech(np.concatenate([A,d["y"][:,None]],1),p); assert pv==list(range(nc)); x=E[:,-1]; o=0; out={}
    for k in (1,2):
        a,b=len(B[k]),len(B[r-k]); M=x[o:o+a*b].reshape(a,b); o+=a*b; assert gr.rank(M,p)==1
        i,j=[int(t[0]) for t in np.nonzero(M)]; out[k]=M[:,j]; out[r-k]=M[i]*U(pow(int(M[i,j]),-1,p))%U(p)
    return {k:([f for f,c in zip(B[k],w) if c],[int(c) for c in w if c]) for k,w in out.items()}
def fourmass2(v,z,m):
    """sqrt(Delta) and [(s,C)] for the branches +-, k = 2 four-mass function without z_m (C has a zero column there)."""
    ix=[(m+1+q)%n for q in range(8)]; z8=z[ix]; f=FOURMASS8[0]; Cs=solve_cell(v,f,dual(v,z8)); root=solve_cell.root*v.pw(det0(z8[:4],v.pi),2)%v.p; out=[]
    for C in Cs: s,C8=residue(v,f,C,z8); D=np.zeros((2,n,z.shape[2]),U); D[:,ix]=C8; out.append((s,D))
    return root,out
def fourmass3(v,z,m):
    """The parity image of fourmass2: the k = 2 function of the dual twistors W_i = (i-1 i i+1), mapped to k = 3 in ker z."""
    N=z.shape[2]; p=v.pi; W=np.zeros((n,4,N),U)
    for i in range(n):
        a=z[[(i+q)%n for q in (-1,0,1)]]
        for c in range(4): w=det0(a[:,[q for q in range(4) if q!=c]],p); W[i,c]=v.neg(w) if c%2 else w
    root,two=fourmass2(v,W,m)
    for a in fourmass_box(m): root=root*v.inv(det0(z[[(a+q)%n for q in (-2,-1,0,1)]],p))%v.p      # <W_{a-1} W_a W_{b-1} W_b> = <a-2..a+1><b-2..b+1><a-1 a b-1 b>
    D=dual(v,z); Db=dualD(v,D); E=np.stack([Db[:,(j+2)%n] for j in range(n)],1)                     # ker W = row span of E diag(w)
    M=np.stack([E[a]*W[:,c]%v.p for a in range(5) for c in range(4)]); w=v.null(M); assert w.shape[0]==1; F=E*w[0][None]%v.p
    out=[]
    for s_,C2 in two:
        R,pv=v.rref(np.concatenate([F[:,:5].transpose(1,0,2),C2[:,:5].transpose(1,0,2)],1)); assert pv[:5]==list(range(5)); X=R[:5,5:].transpose(1,0,2)
        assert np.array_equal(v.matmul(X,F),C2)
        C=v.matmul(v.null(X),D); g=perm_of_matrix([[int(C[i,j,0]) for j in range(n)] for i in range(3)],n,p); assert cell_dim(g)==12
        s,C3=residue(v,g,C,z); out.append((s,C3))
    return root,out
def fourmass_box(m): return tuple(sorted((m+2*q)%n for q in (1,2,3,4)))
def disc(X_,p,b):
    P=U(p); a_,b_,c_=X_(b[0],b[2])*X_(b[1],b[3])%P,X_(b[0],b[1])*X_(b[2],b[3])%P,X_(b[0],b[3])*X_(b[1],b[2])%P; e=(a_+P-b_+P-c_)%P
    return (e*e%P+P-U(4)*(b_*c_%P)%P)%P
def sample9(a):
    for q in range(4):
        try: return batch9(a[:1]+(a[1]+10**6*q,)+a[2:])
        except ZeroDivisionError: print("batch",a[1],"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
def batch9(a):
    p,seed,N,T,B,t=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U)
    h,X_=integrand_coefficients(v,z,rng,T); Ar=mhvbar(v,z); h=h*Ar%v.p; m={}; tr={}
    for k in B:
        I=[(s,X) for _,s,X in (inv2(v,z,B[2])[0] if k==2 else inv3(v,z,B[3]))] if k in (2,3) else [x[0] for _,x in invariants(v,z,k,B[k])[0]]
        m[k]=minors(p,np.array([X for _,X in I],U),np.array([s for s,_ in I],U))
        O=orbit_sum(v,z,k,t[k][0],kind(n,k)); tr[k]=minors(p,np.array([X for o in O for _,X in o],U),np.array([s*U(c)%v.p for o,c in zip(O,t[k][1]) for s,_ in o],U))
    cols=[Ar[None]]+[pair(p,m[k],tr[r-k],r).sum(1)%v.p for k in (1,2,3,4)]
    four=np.zeros((n,2,N),U); ok=np.zeros((n,N),bool)
    for b in range(n):
        d=disc(X_,p,fourmass_box(b)); ok[b]=v.pw(d,(p-1)//2)==1; q=ok[b]
        if not q.any(): continue
        for i,fm in enumerate((fourmass2,fourmass3)):
            root,two=fm(v,z[...,q],b); assert np.array_equal(root*root%v.p,d[q]),"discriminant"
            M=minors(p,np.array([C[:,4:] for _,C in two],U),np.array([s for s,_ in two],U)); w=pair(p,M,tuple(x[...,q] if isinstance(x,np.ndarray) else x for x in tr[r-2-i]),r).sum(1)%v.p
            four[b,i,q]=v.sub(w[0],w[1])*root%v.p
    nums={(b,e):X_(*e[0])*X_(*e[1])%v.p for b in boxes(n) for e in numerators(n,b)}
    return h,np.concatenate(cols),nums,four,ok
def in_span(E,pv,nu,c):
    """Is column c of the reduced system a combination of its first nu columns?"""
    return c not in pv and not E[sum(q<nu for q in pv):,c].any()
def system(i):
    """One box or pentagon: label, numerators, unknowns, solvable, free coefficients, solution (free ones set to 0), the coefficients of the new
    elements, solvable without the k = 2 / the k = 3 / both elements, and for every f-graph whether its coefficient + 1 is still solvable."""
    b=(bx+pn)[i]; e=[None]; q=slice(None); nq=0; A=C
    if i<len(bx):
        e=ni[b]; A=np.concatenate([C*nums[(b,x)]%v.p for x in e])
        if b in sqb: A=np.concatenate([A,four[sqb[b]]]); q=okp[sqb[b]]; nq=2
    nu=len(A); A=np.concatenate([A,h[i][None],hg[:,i]])[:,q][:,:nu+60]
    if A.shape[1]<nu+40: raise RuntimeError("too few points")
    E,pv=gr.ech(A.T,p); ok=in_span(E,pv,nu,nu); fr=[c for c in range(nu) if c not in pv]; x=[0]*nu
    for j,c in enumerate(pv):
        if c<nu: x[c]=int(E[j,nu])
    sq=[int(E[pv.index(c),nu]) if c in pv and not E[pv.index(c),fr].any() else None for c in range(nu-nq,nu)] if ok else []; wo=[]
    for drop in (((nu-2,),(nu-1,),(nu-2,nu-1)) if nq else ()):
        K=[c for c in range(nu+1) if c not in drop]; F,pw=gr.ech(A[K].T,p); wo.append(in_span(F,pw,len(K)-1,len(K)-1))
    return b,len(e),nu,ok,len(fr)+len(e),x if ok else None,sq,wo,[in_span(E,pv,nu,nu+1+g) for g in range(len(hg))]
if __name__=="__main__":
    p=int(sys.argv[1]); procs=int(sys.argv[2]); t0=time.time(); v=V(p); fg=load_fgraphs(6)
    T=[free_point_terms(n,[(e,m,Fraction(1))]) for e,m,*_ in fg]; cg=[c.numerator*pow(c.denominator,-1,p)%p for _,_,c,*_ in fg]
    t=tree_vectors(p); bx=boxes(n); pn=pents(n); ni={b:numerators(n,b) for b in bx}; sqb={fourmass_box(m):m for m in range(n)}
    print(f"n=9 p={p}: f-graphs {len(fg)}, terms in the limit {sum(map(len,T))}, boxes {len(bx)}, numerators {sum(map(len,ni.values()))}, pentagons {len(pn)}, orbits in the trees",{k:len(x[0]) for k,x in t.items()},f"{time.time()-t0:.0f}s",flush=True)
    fn=f"basis9_{p}.pkl"
    with Pool(procs) as po:
        if os.path.exists(fn): B=pickle.load(open(fn,"rb"))
        else: B={k:b for k,b,_ in po.map(base,[(k,p) for k in (1,2,3,4)],chunksize=1)}; pickle.dump(B,open(fn,"wb"))
        size=[1]+[len(B[k]) for k in (1,2,3,4)]; nc=sum(size); N=2*(3*nc+62)+400; ch=20
        print("invariants per sector",size+[1],"points",-(-N//ch)*ch,f"{time.time()-t0:.0f}s",flush=True)
        R=po.map(sample9,[(p,40000+i,ch,T,B,t) for i in range(-(-N//ch))],chunksize=1)
    hg=np.concatenate([x[0] for x in R],2); C=np.concatenate([x[1] for x in R],1); nums={q:np.concatenate([x[2][q] for x in R]) for q in R[0][2]}; four=np.concatenate([x[3] for x in R],2); okp=np.concatenate([x[4] for x in R],1); del R
    h=np.zeros(hg.shape[1:],U)
    for c,x in zip(cg,hg): h=(h+x*U(c))%v.p
    print(f"evaluated {time.time()-t0:.0f}s",flush=True)
    order=sorted(range(len(bx+pn)),key=lambda i:-(len(ni[bx[i]]) if i<len(bx) else 1))
    with Pool(procs) as po: S=po.map(system,order,chunksize=1)
    from collections import Counter
    rep=Counter((("box" if len(b)==4 else "pentagon")+(" four-mass" if b in sqb else ""),J,nu,ok,ker,3*J) for b,J,nu,ok,ker,*_ in S)
    for k,c in sorted(rep.items()): print(f"  {c} x {k[0]}: numerators {k[1]}, unknowns {k[2]}, solvable {k[3]}, free {k[4]} (expected {k[5]})")
    half=lambda x: None if x is None else next((f"{s}/2" for s in range(-8,9) if (2*x-s)%p==0),x)
    print("four-mass boxes: coefficients of sqrt(Delta)(Y+ - Y-) in L_2, L_3, in the scale of the recovered trees:",{s[0]:[half(x) for x in s[6]] for s in S if s[7]})
    print("  solvable without the element of k = 2 / k = 3 / both:",sorted(Counter(tuple(s[7]) for s in S if s[7]).items()))
    bad=sorted(s[0] for s in S if not s[3]); print("no solution for:",len(bad),bad[:12],"; total free coefficients",sum(s[4] for s in S),"; expected",3*(sum(map(len,ni.values()))+len(pn)))
    print("controls: number of the",len(S),"systems without solution when the coefficient of f-graph g is changed by 1:",[sum(not s[8][g] for s in S) for g in range(len(fg))],f"{time.time()-t0:.0f}s",flush=True)
    pickle.dump({"trees":t,"basis":B,"solution":{s[0]:s[5] for s in S}},open(f"oneloop9_{p}.pkl","wb"))
