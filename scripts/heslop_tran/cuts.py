"""Quadruple cuts of the extracted L_2 at n = 8: a check that uses neither the correlator nor the fitted trees.

For each of the 70 boxes and each of the two solutions l_1, l_2 of x_al^2 = x_bl^2 = x_cl^2 = x_dl^2 = 0, the product of the four corner
tree amplitudes (Parke-Taylor factors, three-point amplitudes, BCFW), summed over the exchanged N = 4 multiplet, is compared with the
residue of L_2: box coefficient + odd pentagons at l_i. The mean of the two residues tests the box coefficients (with sqrt(Delta)(Y_+ - Y_-)
for the four-mass boxes) and the difference tests the pentagons. The overall sign comes from the four-point MHV box, that of L_2 from the
sign of the tree A_2 (the correlator does not fix it). Written independently of oneloop.py.
usage: p points   (needs oneloop8_{p}.npz, recovered8_{p}.npz, amplitudes8_{p}.npz)"""
import sys, itertools, numpy as np
from collections import Counter
from math import prod
from oneloop import *
from n4ne.bcfw import amplitude, originals
from n4ne.field import GF

def inv(a): return pow(int(a)%p,-1,p)
def br(a,b): return (a[0]*b[1]-a[1]*b[0])%p
def det(A):
    A=[list(map(int,r)) for r in A]; n=len(A); v=1
    for i in range(n):
        j=next((j for j in range(i,n) if A[j][i]%p),None)
        if j is None: return 0
        if i!=j: v=-v; A[j],A[i]=A[i],A[j]
        b=A[i][i]; v=v*b%p; iv=inv(b)
        for j in range(i+1,n):
            c=A[j][i]*iv%p
            if c:
                for k in range(i+1,n): A[j][k]=(A[j][k]-c*A[i][k])%p
    return v%p
def regions(la,mu):
    """x_i as 2 x 2 matrices from the line (z_{i-1}, z_i); with mu = chi, the fermionic region coordinates."""
    return np.array([np.array([[la[i,1],-la[i-1,1]],[-la[i,0],la[i-1,0]]],object)@mu[[i-1,i]]*inv(br(la[i-1],la[i]))%p for i in range(len(la))])
def pluecker(x):
    a,b=np.column_stack([np.eye(2,dtype=object),x])
    return [(a[i]*b[j]-a[j]*b[i])%p for i,j in itertools.combinations(range(4),2)]
def cut_points(B,x):
    """The two solutions of det(x_i - y) = 0, i in B."""
    M=np.array([[x[i][1,1],-x[i][1,0],-x[i][0,1],x[i][0,0],br(*x[i])] for i in B],object); M=(M[1:]-M[:1])%p
    C=M[:,:3]; iv=inv(det(C))
    def cramer(y):
        A=C.copy()
        for i in range(3):
            A[:,i]=y; yield det(A)*iv%p
            A[:,i]=C[:,i]
    a=np.array([*cramer(M[:,4]),0],object).reshape(2,2); d=np.array([*cramer(-M[:,3]),1],object).reshape(2,2)
    f=br(*(a-x[B[0]])); h=br(*d); g=(br(*(a+d-x[B[0]]))-f-h)%p; D=(g*g-4*f*h)%p; t=pow(int(D),(p+1)//4,p)
    if t*t%p!=D: return []
    out=[(a+d*((b-g)*inv(2*h)%p))%p for b in (t,-t)]
    assert all({i for i in range(len(x)) if br(*(x[i]-y))==0}==set(B) for y in out)
    return out
def PT(L): return prod(br(L[i-1],L[i]) for i in range(len(L)))%p
def spinor(P):
    l=np.array([P[1,0],-P[0,0]],object)%p; return l,P[1]*inv(l[0])%p

# Grassmann columns: 0-3 the four cut legs, 4-5 dummies that remove the external supercharge, 6-9 the last four external twistors
unit=np.eye(10,dtype=object); minor=list(itertools.combinations(range(4),2)); sym=list(itertools.combinations_with_replacement(range(6),4))
def tensor(a): return np.array([prod(a[i] for i in s)%p for s in sym],object)      # det(C chi)^4 as a quartic in the 2 x 2 minors
def corner(i,j,b,cut,x,la,eta,kmax=2):
    """The tree with external legs i..j-1 between two cut legs: [(N^kMHV degree, prefactor, rows of Grassmann delta functions)]."""
    N=len(x); m=(j-i)%N; ix=[(i+t)%N for t in range(m)]; l1,t1=spinor(x[i]-cut); l2,t2=spinor(x[j]-cut)
    L=[l1,*la[ix],l2]; E=np.stack([unit[b],*eta[ix],-unit[(b+1)%4]])
    if m==1 and br(l1,la[i])==0:                                     # three-point anti-MHV
        t=(x[j]-x[i])[1]*inv(la[i,0])%p; T=[t1,t,-t2]; w=np.array([br(t,-t2),br(-t2,t1),br(t1,t)],object)
        return [(-1,inv(PT(T)),(w@E%p)[None])]
    den=inv(PT(L)); Q=np.array(L,object).T@E%p; out=[(0,den,Q)]
    if m<=2: return out
    theta=np.zeros((2,E.shape[1]),object); chi=[]
    for l,e in zip(L,E): chi.append(l@theta%p); theta=(theta+np.outer(np.array([-l[1],l[0]],object),e))%p
    Z=[[*l,*(l@a%p)] for l,a in zip(L,[cut,*x[ix],cut])]; tw=originals([[F(int(w)) for w in q] for q in Z],F)
    for k in range(1,min(kmax,m-2)+1):
        for s,C in amplitude(tw,k,F):
            out.append((k,s.v*den%p,np.vstack([Q,np.array([[w.v for w in r] for r in C],object)@np.array(chi,object)%p])))
    return out
def sewn(B,cut,x,la,eta):
    plans=[corner(i,B[(b+1)%4],b,cut,x,la,eta) for b,i in enumerate(B)]; out=np.zeros(len(sym),object); pref=PT(la)*inv(br(la[0],la[1]))**4%p
    for r in itertools.product(*plans):
        if sum(t[0] for t in r): continue
        M=np.vstack([t[2] for t in r]); out=(out+tensor([det(M[:,[*range(6),6+i,6+j]]) for i,j in minor])*(pref*prod(t[1] for t in r)%p))%p
    return out
def four_points(rng):
    """S / (x_02^2 x_13^2) for the four-point MHV box at both cut solutions."""
    z=rng.integers(1,p,size=(4,4)).astype(object); la=z[:,:2]; x=regions(la,z[:,2:]); eta=np.zeros((4,10),object); eta[0,4]=eta[1,5]=1; out=[]
    for y in cut_points(range(4),x):
        c=[corner(i,(i+1)%4,i,y,x,la,eta)[0] for i in range(4)]; S=det(np.vstack([t[2] for t in c])[:,:6])**4*prod(t[1] for t in c)*PT(la)*inv(br(la[0],la[1]))**4
        out.append(S*inv(br(*(x[0]-x[2]))*br(*(x[1]-x[3])))%p)
    return out
def compare(z,bas,co,sign):
    """{(box type, mean agrees, difference agrees, both residues agree)} over the 70 boxes at the external point z (8 x 4)."""
    v=V(p); Z=z[:,:,None].astype(U); Y=lambda s,X: tensor([br(*X[:,[i,j],0].astype(object)) for i,j in minor])*int(s[0])%p
    ys=np.array([Y(*t[0]) for _,t in invariants(v,Z,2,bas)[0]],object); value=lambda key: np.array([co[key+(j,)] for j in range(len(bas))],object)@ys%p
    la=z[:,:2]; x=regions(la,z[:,2:]); theta=regions(la,np.vstack((np.zeros((4,10),object),unit[6:])))
    eta=np.array([(theta[(i+1)%8]-theta[i])[1]*inv(la[i,0])%p for i in range(8)]); assert not (la.T@eta%p).any(); eta[0,4]=eta[1,5]=1
    odd={b:value((b,2,"odd")) for b in pents(8)}; pl=[pluecker(i) for i in x]; box={}
    for b in boxes(8):
        box[b]=np.zeros(len(sym),object)
        for e in numerators(8,b): box[b]=(box[b]+value((b,2,e))*(br(*(x[e[0][0]]-x[e[0][1]]))*br(*(x[e[1][0]]-x[e[1][1]]))%p))%p
    for f in FOURMASS8:
        b=tuple(sorted((j+1)%8 for j in range(8) if f[j]==j+1)); I=invariants(v,Z,2,[f])[0][0][1]
        root=int(solve_cell.root[0])*det(z[:4])**2*inv(prod(br(la[i-1],la[i]) for i in b))%p; box[b]=(box[b]+(Y(*I[0])-Y(*I[1]))*root*co[(b,"sqrt",None,0)])%p
    out=Counter(); eq=lambda a,b: not ((a-sign*b)%p).any()
    for b in boxes(8):
        S=[]; O=[]; g=[(b[(i+1)%4]-b[i])%8 for i in range(4)]
        for y in cut_points(b,x):
            o=np.zeros(len(sym),object)
            for t in odd:
                if set(b)<set(t):
                    u,=set(t)-set(b); o=(o+det([pl[i] for i in t]+[pluecker(y)])*inv(br(*(x[u]-y)))*odd[t])%p
            S.append(sewn(b,y,x,la,eta)); O.append(o)
        if len(S)<2: raise RuntimeError(f"cut of {b} not solvable mod p")
        out["".join(map(str,min(g[i:]+g[:i] for i in range(4)))),eq(S[0]+S[1],2*box[b]),eq(S[0]-S[1],O[0]-O[1]),eq(S[0],box[b]+O[0]) and eq(S[1],box[b]+O[1])]+=1
    return out
def report(name,c):
    n=sum(c.values()); print(f"{name}: boxes compared {n}; mean over the two solutions agrees for {sum(m for (_,a,_,_),m in c.items() if a)}, difference for {sum(m for (_,_,a,_),m in c.items() if a)}, both residues for {sum(m for (*_,a),m in c.items() if a)}",flush=True)

if __name__=="__main__":
    p=int(sys.argv[1]); N=int(sys.argv[2]); F=GF(p); v=V(p); rng=np.random.default_rng(63421); d=np.load(f"oneloop8_{p}.npz"); bas=basis(8,p)[2]
    co={eval(k):int(w) for k,w in zip(d["labels"].tolist(),d["values"])}; co={k:w for k,w in co.items() if k[1] in (2,"sqrt")}; assert -1 not in co.values(),"L_2 not fixed"
    a,b=(np.load(f"{f}8_{p}.npz")["t2"].astype(object) for f in ("recovered","amplitudes")); s2=1 if not ((a-b)%p).any() else -1; assert not ((a-s2*b)%p).any()
    s4={x if x==1 else x-p for _ in range(3) for x in four_points(rng)}; assert s4 in ({1},{-1}),s4; s4,=s4
    print(f"p={p}: four-point box: product of corners / (x_02^2 x_13^2) = {s4}; sign of the recovered A_2 relative to BCFW {s2}"); sign=s4*s2
    z=points(v,8,N,rng).astype(object); tot=Counter()
    for i in range(N): tot+=compare(z[...,i],bas,co,sign)
    report("L_2",tot); print("  by corner sizes:",dict(sorted(Counter({t:sum(m for q,m in tot.items() if q[0]==t) for t in {q[0] for q in tot}}).items())))
    ok=all(all(q[1:]) for q in tot)
    # controls: one wrong number each
    for name,key in (("control, one pentagon coefficient + 1",next(k for k in co if k[2]=="odd")),("control, four-mass coefficient -> 0",next(k for k in co if k[1]=="sqrt"))):
        c2=dict(co); c2[key]=0 if key[1]=="sqrt" else c2[key]+1; report(name,compare(z[...,0],bas,c2,sign))
    print("ALL AGREE" if ok else "DISAGREEMENT"); sys.exit(not ok)
