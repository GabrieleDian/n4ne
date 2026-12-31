"""Quadruple cuts of the one-loop solution at n = 9 (oneloop9.py), as in cuts.py: products of four trees, without the correlator.

The correlator fixes L_k only up to L_k -> L_k + T_k J, L_{5-k} -> L_{5-k} - T_{5-k} J. So at every cut solution y the test is
    S_k(y) = residue of L_k + T_k J_k(y),  with J_k the same for all fermionic directions (three random ones) and J_{5-k} = -J_k,   k = 1..4,
and for k = 0, 5, where only the sum is in the solution, S_0(y_1) + S_0(y_2) = its residue (S_5(y_1)/T_5 = S_0(y_2) by parity).
usage: p points procs   (in the directory of oneloop9_{p}.pkl)"""
import sys, pickle
import cuts
from cuts import *
from oneloop9 import *
from cyc import value
from n4ne.bcfw import amplitude, originals
NW=3
def setup(q):
    global p,F,v,sol,B,t,sizes,s4
    p=q; cuts.p=q; cuts.unit=np.eye(10,dtype=object); cuts.F=GF(q); F=cuts.F; v=V(q); d=pickle.load(open(f"oneloop9_{q}.pkl","rb")); sol,B,t=d["solution"],d["basis"],d["trees"]; sizes=[1]+[len(B[k]) for k in (1,2,3,4)]
    s4,=set(x for x in four_points(np.random.default_rng(5))); assert s4 in (1,q-1)
def sewn_k(K,b,cut,x,la,eta,plans,W):
    """The four trees glued together, N^K MHV: value for each fermionic direction W[j] (5,K)."""
    out=[0]*NW; pref=PT(la)*inv(br(la[0],la[1]))**4%p
    for r_ in itertools.product(*plans):
        if sum(q[0] for q in r_)!=K-2: continue
        M=np.vstack([q[2] for q in r_]); c=pref*prod(q[1] for q in r_)%p
        for j in range(NW): out[j]=(out[j]+c*pow(det(np.hstack([M[:,:6],M[:,6:]@W[j]%p])),4,p))%p
    return out
def one(a):
    q,seed,part,parts,wrong=a; setup(q); rng=np.random.default_rng(seed); Z=rng.integers(1,p,size=(n,4,1)).astype(U); z=Z[:,:,0].astype(object)
    W={k:rng.integers(1,p,size=(NW,5,k)).astype(object) for k in range(5)}; val=lambda k,s,X: [int(s)*pow(det(X.astype(object)@W[k][j]%p),4,p)%p for j in range(NW)]
    Y={0:np.ones((1,NW),object)}; T={}; lam={}; tw=originals([[F(int(w)) for w in l] for l in z],F)
    for k in (1,2,3,4):
        I=[(s,X) for _,s,X in (inv2(v,Z,B[2])[0] if k==2 else inv3(v,Z,B[3]))] if k in (2,3) else [x[0] for _,x in invariants(v,Z,k,B[k])[0]]
        Y[k]=np.array([val(k,s[0],X[:,:,0]) for s,X in I],object); O=orbit_sum(v,Z,k,t[k][0],kind(n,k))
        T[k]=[sum(c*val(k,s[0],X[:,:,0])[j] for o,c in zip(O,t[k][1]) for s,X in o)%p for j in range(NW)]
        A=[sum(s.v*pow(det(np.array([[w.v for w in l[4:]] for l in C],object)@W[k][j]%p),4,p) for s,C in amplitude(tw,k,F))%p for j in range(NW)]
        l_={x*inv(y)%p for x,y in zip(T[k],A)}; assert len(l_)==1,"recovered tree not proportional to BCFW"; lam[k],=l_
    lam[0]=1; T[0]=[1]*NW
    unit10=np.eye(11,dtype=object); cuts.unit=unit10; la=z[:,:2]; x=regions(la,z[:,2:]); th=regions(la,np.vstack((np.zeros((4,11),object),unit10[6:])))
    eta=np.array([(th[(i+1)%n]-th[i])[1]*inv(la[i,0])%p for i in range(n)]); eta[0,4]=eta[1,5]=1; pl=[pluecker(i) for i in x]; off=np.cumsum([0]+sizes)
    def res(b,k,e=0):
        c=sol[b]; o=e*off[-1]+off[k]; return np.array(c[o:o+sizes[k]],object)@Y[k]%p
    cnt=Counter()
    for i,b in enumerate(boxes(n)):
        if i%parts!=part: continue
        ys=cut_points(b,x); ty="".join(map(str,sorted((b[(i+1)%4]-b[i])%n for i in range(4))))
        if len(ys)<2: cnt[ty,"cut not rational at this point"]+=1; continue
        L={k:sum(res(b,k,e)*(br(*(x[q[0][0]]-x[q[0][1]]))*br(*(x[q[1][0]]-x[q[1][1]]))%p) for e,q in enumerate(numerators(n,b)))%p for k in range(5)}
        m=next((m for m in range(n) if fourmass_box(m)==b),None)
        if m is not None and "sqrt" not in wrong:
            for k,fm in ((2,fourmass2),(3,fourmass3)):
                root,two=fm(v,Z,m); y=[val(k,s[0],C[:,4:,0]) for s,C in two]; c=int(root[0])*sol[b][-2+k-2]*inv(prod(br(la[i-1],la[i]) for i in b))%p
                L[k]=(L[k]+c*(np.array(y[0],object)-np.array(y[1],object)))%p
        S0=0; R0=0; good=True
        for y in ys:
            P={k:L[k].copy() for k in range(5)}
            for t5 in pents(n):
                if set(b)<set(t5):
                    u,=set(t5)-set(b); e=det([pl[i] for i in t5]+[pluecker(y)])*inv(br(*(x[u]-y)))%p
                    for k in range(5): P[k]=(P[k]+e*res(t5,k)*(2 if "pentagon" in wrong and k==2 else 1))%p
            plans=[corner(i,b[(q+1)%4],q,y,x,la,eta,4) for q,i in enumerate(b)]; J={}
            for k in range(5):
                S=[s4*lam[k]*w%p for w in sewn_k(k,b,y,x,la,eta,plans,W[k])]
                if k==0: S0+=S[0]; R0+=P[0][0]; continue
                d={(s-int(w))*inv(q)%p for s,w,q in zip(S,P[k],T[k])}; good&=len(d)==1; J[k]=min(d)
            good&=(J[1]+J[4])%p==0 and (J[2]+J[3])%p==0
        good&=(2*S0-R0)%p==0
        cnt[ty,"agrees" if good else "DIFFERS"]+=1
    return cnt
if __name__=="__main__":
    q=int(sys.argv[1]); N=int(sys.argv[2]); procs=int(sys.argv[3]); print(f"n=9 p={q}: {N} points")
    with Pool(procs) as po:
        for name,wrong,M in (("solution",(),N),("control: pentagons of L_2 doubled",("pentagon",),1),("control: without the sqrt(Delta) elements",("sqrt",),1)):
            c=sum(po.map(one,[(q,900+i,a,procs,wrong) for i in range(M) for a in range(procs)],chunksize=1),Counter()); print(name,":",dict(Counter({k:sum(m for (_,w),m in c.items() if w==k) for k in {w for _,w in c}})))
            print("   by corner sizes",dict(sorted(c.items())) if name=="solution" else {k[0]:m for k,m in sorted(c.items()) if k[1]=="DIFFERS"},flush=True)
