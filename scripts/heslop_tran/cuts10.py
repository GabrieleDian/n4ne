"""Quadruple cuts of the one-loop solution at n = 10 (oneloop10.py), as in cuts9.py: products of four trees, without the correlator.

One box of every rotation class, at both solutions y of its cut. The correlator fixes L_k up to L_k -> L_k + T_k J, L_{6-k} -> L_{6-k} - T_{6-k} J, so the
test is S_k(y) = residue of L_k + T_k J_k(y) with J_k the same for three random fermionic directions, J_{6-k} = -J_k and hence J_3 = 0; for k = 0, 6 only the
sum over y is tested, S_0(y_1) + S_0(y_2) = half the residue of L_0 T_6 + L_6 (S_6(y_1)/T_6 = S_0(y_2) by parity).
usage: p points procs   (in the directory of oneloop10_{p}.pkl, oneloop10four_{p}.pkl, basis10_full.pkl, trees10_{p}.pkl, glue10_3.pkl)"""
import sys, pickle
import tree10
from oneloop10 import *
import oneloop10, fourmass10, cuts
from cuts import *
from n4ne.bcfw import amplitude, originals
n,r,NW=10,6,3; TYPE=lambda b: "".join(str((b[(i+1)%4]-b[i])%n) for i in range(4))
def setup(q):
    global p,F,v,sol,BB,TR,TT,s4
    p=q; cuts.p=q; cuts.unit=np.eye(10,dtype=object); cuts.F=GF(q); F=cuts.F; v=V(q); TT=table(); BB=pickle.load(open("basis10_full.pkl","rb")); tree10.P0=q; TR=trees(q); sol={}
    for f in ("oneloop10","oneloop10four"): sol.update(pickle.load(open(f"{f}_{q}.pkl","rb"))[1])
    s4,=set(four_points(np.random.default_rng(5))); assert s4 in (1,q-1); cuts.unit=np.eye(6+r,dtype=object)
def sewn_k(K,la,plans,W):
    """The four trees glued together, N^K MHV: value for each fermionic direction W[j] (r,K)."""
    out=[0]*NW; pref=PT(la)*inv(br(la[0],la[1]))**4%p
    for x in itertools.product(*plans):
        if sum(q[0] for q in x)!=K-2: continue
        M=np.vstack([q[2] for q in x]); c=pref*prod(q[1] for q in x)%p
        for j in range(NW): out[j]=(out[j]+c*pow(det(np.hstack([M[:,:6],M[:,6:]@W[j]%p])),4,p))%p
    return out
def one(a):
    seed,wrong=a; rng=np.random.default_rng(seed); Z=fourmass10.square_points(v,1,rng); z=Z[:,:,0].astype(object); W={k:rng.integers(1,p,size=(NW,r,k)).astype(object) for k in range(r)}
    val=lambda k,s,X: [int(s)*pow(det(X.astype(object)@W[k][j]%p),4,p)%p for j in range(NW)]; Y={0:np.ones((1,NW),object)}; T={0:[1]*NW}; lam={0:1,r:1}; tw=originals([[F(int(w)) for w in l] for l in z],F)
    for k in range(1,r):
        M,s,g=values(v,Z,k,BB[k],TT); w=np.array([minors(p,W[k][j].astype(U).T[None,:,:,None],np.ones((1,1),U))[0][0,:,0] for j in range(NW)]); y=np.zeros((len(BB[k]),NW),U)
        for j in range(NW): np.add.at(y[:,j],g,s[:,0]*v.pw((M[:,:,0]*w[j]%v.p).sum(1)%v.p,4)%v.p)
        Y[k]=(y%v.p).astype(object); T[k]=[0]*NW
        for x,c in zip(symmetrised(v,Z,k,TR[k][0],TT),TR[k][1]):
            for s,X in x: T[k]=[(t+c*u)%p for t,u in zip(T[k],val(k,s[0],X[:,:,0]))]
        A=[sum(s.v*pow(det(np.array([[w.v for w in l[4:]] for l in C],object)@W[k][j]%p),4,p) for s,C in amplitude(tw,k,F))%p for j in range(NW)]
        l_={x*inv(y)%p for x,y in zip(T[k],A)}; assert len(l_)==1,"recovered tree not proportional to BCFW"; lam[k],=l_
    unit=cuts.unit; la=z[:,:2]; x=regions(la,z[:,2:]); th=regions(la,np.vstack((np.zeros((4,6+r),object),unit[6:])))
    eta=np.array([(th[(i+1)%n]-th[i])[1]*inv(la[i,0])%p for i in range(n)]); eta[0,4]=eta[1,5]=1; pl=[pluecker(i) for i in x]; off=np.cumsum([0,1]+[len(BB[k]) for k in range(1,r)])
    res=lambda b,k,e=0: sol[b][0][e*off[-1]+off[k]:e*off[-1]+off[k+1]].astype(object)@Y[k]%p; cnt=Counter(); reps=[b for b in boxes(n) if min(tuple(sorted((x+t)%n for x in b)) for t in range(n))==b]
    for b in reps:
        ys=cut_points(b,x)
        if len(ys)<2: cnt[TYPE(b),"cut not rational at this point"]+=1; continue
        L={k:sum(res(b,k,e)*(br(*(x[q[0][0]]-x[q[0][1]]))*br(*(x[q[1][0]]-x[q[1][1]]))%p) for e,q in enumerate(numerators(n,b)))%p for k in range(r)}
        if "sqrt" not in wrong:
            for (_,k,l),c in sol[b][1]:
                root,E=fourmass10.elements(v,Z,b,k); y=[val(k,s[0],C[:,4:,0]) for s,C in dict(E)[l]]; c=c*int(root[0])*inv(prod(br(la[i-1],la[i]) for i in b))%p
                L[k]=(L[k]+c*(np.array(y[0],object)-np.array(y[1],object)))%p
        S0=R0=0; good=True
        for y in ys:
            P={k:L[k].copy() for k in range(r)}
            for t5 in pents(n):
                if set(b)<set(t5):
                    u,=set(t5)-set(b); e=det([pl[i] for i in t5]+[pluecker(y)])*inv(br(*(x[u]-y)))%p
                    for k in range(r): P[k]=(P[k]+e*res(t5,k)*(2 if "pentagon" in wrong and k==3 else 1))%p
            plans=[corner(i,b[(q+1)%4],q,y,x,la,eta,r-1) for q,i in enumerate(b)]; J={}
            for k in range(r):
                S=[s4*inv(lam[r-k])*w%p for w in sewn_k(k,la,plans,W[k])]
                if k==0: S0+=S[0]; R0+=P[0][0]; continue
                d={(s-int(w))*inv(q)%p for s,w,q in zip(S,P[k],T[k])}; good&=len(d)==1; J[k]=min(d)
            good&=(J[1]+J[5])%p==0 and (J[2]+J[4])%p==0 and J[3]==0
        good&=(2*S0-R0)%p==0; cnt[TYPE(b),"agrees" if good else "DIFFERS"]+=1
    return cnt
if __name__=="__main__":
    q,N,procs=map(int,sys.argv[1:4]); setup(q); init(); print(f"n=10 p={q}: {N} points, one box of each of the 22 rotation classes",flush=True)
    with Pool(procs) as po:
        for name,wrong,M in (("solution",(),N),("control: pentagons of L_3 doubled",("pentagon",),2),("control: without the sqrt(Delta) elements",("sqrt",),2)):
            c=sum(po.map(one,[(900+i,wrong) for i in range(M)],chunksize=1),Counter()); print(name,":",dict(Counter({k:sum(m for (_,w),m in c.items() if w==k) for k in {w for _,w in c}})))
            print("   by corner sizes",dict(sorted(c.items())) if name=="solution" else {k[0]:m for k,m in sorted(c.items()) if k[1]=="DIFFERS"},flush=True)
