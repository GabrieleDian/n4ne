"""One loop at n = 10 from F^(7): A_6 H^(1) = sum_{k=0}^{6} L_k T_{6-k}, box by box and pentagon by pentagon as in oneloop9.py.

The trees are those of tree10.py (from F^(6)); they are cyclic, so one box of every rotation class is enough; L_k is not assumed cyclic or parity
symmetric. Ansatz for L_k: all rational invariants x (box with a numerator, or odd pentagon). The 25 four-mass boxes (3 classes) need further elements
sqrt(Delta)(Y_+ - Y_-), those of fourmass10.py for k = 2, 3, 4: "four" does these, "fit" all other boxes and the pentagons. In "fit" the boxes with one
numerator and the pentagons share one matrix. Controls: every coefficient of F^(7) changed by 1; in "four" also without the new elements of one or all k.
usage: basis p procs | fit p procs | four p procs   (in a directory with glue10_3.pkl, trees10_{p}.pkl; basis writes basis10_full.pkl)"""
import tree10, tree10rot, fourmass10, os, sys, time, pickle
from tree10 import *
from oneloop import integrand_coefficients, free_point_terms, boxes, pents, numerators, mhvbar
SIZE={1:126,2:1674,3:3781}
def values(v,z,k,fs,T):
    """The invariants as fourth powers: minors (terms,C(6,k),N), s (terms,N), group (terms). An entry ("B",t) is a rotation of extra10.CELL_B, summed
    over its two solutions; k = 4, 5 are labelled by the k = 2, 1 cells they are dual to."""
    M=[None]*len(fs); S=[None]*len(fs); ix=[i for i,f in enumerate(fs) if f[0]!="B"]
    for l in range(0,len(ix),400):
        J=ix[l:l+400]; x=plain(v,z,k,[fs[i] for i in J],T); s=np.array([a for a,_ in x],U); m=minors(v.pi,np.array([C if k==3 and C.shape[1]==6 else C[:,4:] for _,C in x],U),s)[0]
        for i,a,b in zip(J,m,s): M[i]=a[None]; S[i]=b[None]
    for i,f in enumerate(fs):
        if f[0]=="B":
            w,s,C=cell_B(v,np.roll(z,-f[1],0)); q=trace_terms(w,s,minors2(w,np.roll(C,f[1],1)[:,4:])); S[i]=np.array([a for a,_ in q],U); M[i]=np.array([b for _,b in q],U)
    return np.concatenate(M),np.concatenate(S),np.repeat(np.arange(len(fs)),[len(x) for x in S])
def candidates(k,T):
    if k==1: return [cell1(c) for c in itertools.combinations(range(n),5)]
    if k==3: return sorted(T)+[("B",t) for t in range(n)]
    v=V(2147483647); D=dual(v,np.random.default_rng(1).integers(1,v.pi,size=(n,4,1)).astype(U)); return [f for f in cells2(n) if solve2(v,f,D) is not None]
def evalat(a):
    p,k,seed,N,start,fs=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(n,4,N)).astype(U); W=rng.integers(1,p,size=(r,k,N)).astype(U)
    M,s,g=values(v,z,k,fs,TT); b=minors(p,W.transpose(1,0,2)[None],np.ones((1,N),U))[0][0]; x=np.zeros((len(fs),N),U); np.add.at(x,g,s*v.pw((M*b[None]%v.p).sum(1)%v.p,4)%v.p); return k,seed,start,(x%v.p).astype(np.uint32)
def trees(p):
    """{k: (representatives, coefficients)}, sums over 20 rotations and reflections."""
    d=pickle.load(open(f"trees10_{p}.pkl","rb")); B=d["basis"]; w,_=factors(d["x"],{k:len(B[k]) for k in B}); return {k:([f for f,c in zip(B[k],w[k]) if c],[int(c) for c in w[k] if c]) for k in B}
FOUR=False; LAB=[]                                                         # LAB: (box, k, label) of the elements of the four-mass boxes, the last columns
def fourmass(v,z):
    """{k: (minors, s, element, columns)}: the terms +- sqrt(Delta) Y_+- of the elements LAB."""
    out={}
    for k in (2,3,4):
        X=[]; s=[]; at=[]
        for b in fourmass10.REPS:
            root,E=fourmass10.elements(v,z,b,k)
            for l,two in E:
                if (b,k,l) not in LAB: continue
                at.append(NC+LAB.index((b,k,l)))
                for sg,(a,C) in zip((root,v.neg(root)),two): s.append(a*sg%v.p); X.append(C[:,4:])
        s=np.array(s,U); out[k]=(minors(v.pi,np.array(X,U),s)[0],s,np.repeat(np.arange(len(at)),2),at)
    return out
def batch(a):
    for q in range(4):
        try: return batch_(a[0],a[1]+10**6*q,a[2])
        except ZeroDivisionError: print("batch",a[1],"replaced",flush=True)
    raise RuntimeError("four special batches: not accidental")
def batch_(p,seed,N):
    v=V(p); rng=np.random.default_rng(seed); z=fourmass10.square_points(v,N,rng) if FOUR else rng.integers(1,p,size=(n,4,N)).astype(U)
    for q in itertools.combinations(range(n),4):
        if not det0(z[list(q)],p).all(): raise ZeroDivisionError                     # e.g. x_24^2 = 0: boxes and pentagons become dependent
    h,X_=integrand_coefficients(v,z,rng,FT); Ar=mhvbar(v,z); h=h*Ar%v.p; m={}; tr={}
    for k in range(1,6):
        m[k]=values(v,z,k,BB[k],TT); o=[]; o=symmetrised(v,z,k,TR[k][0],TT); s=np.array([a*U(c)%v.p for x,c in zip(o,TR[k][1]) for a,_ in x],U); tr[k]=(minors(p,np.array([X for x in o for _,X in x],U),s)[0],s)
    C=np.empty((NC+len(LAB),N),np.uint32); C[0]=Ar; e4=fourmass(v,z) if FOUR else None
    for q in range(N):
        o=1
        for k in range(1,6):
            j,sg=complement(None,k); M,s,g=m[k]; b,sb=tr[r-k]; b=b[:,j,q].copy()
            for c,x in enumerate(sg):
                if x: b[:,c]=v.neg(b[:,c])
            C[o:o+len(BB[k]),q]=orbit_pairs(p,(M[:,:,q],s[:,q],g,len(BB[k])),(b,sb[:,q],np.zeros(len(b),int),1))[:,0]; o+=len(BB[k])
            if FOUR and k in e4: M,s,g,at=e4[k]; C[at,q]=orbit_pairs(p,(M[:,:,q],s[:,q],g,len(at)),(b,sb[:,q],np.zeros(len(b),int),1))[:,0]
    return h.astype(np.uint32),C,{(b,e):X_(*e[0])*X_(*e[1])%v.p for b in boxes(n) for e in numerators(n,b)}
def solvable(E,pv,nu,c):
    """Echelon form (not reduced): is column c a combination of the first nu columns?"""
    return c not in pv and not E[sum(q<nu for q in pv):,c].any()
def solution(E,pv,nu,rhs,p):
    """The combinations of the first nu columns equal to the columns rhs (rows,m) of an echelon form with unit pivots; free coefficients 0."""
    P=U(p); X=np.zeros((rhs.shape[1],nu),U)
    for i in range(sum(c<nu for c in pv)-1,-1,-1): c=pv[i]; X[:,c]=(rhs[i]+P-(X[:,c+1:]*E[i,c+1:nu]%P).sum(1)%P)%P
    return X.astype(np.uint32)
if __name__=="__main__" and sys.argv[1]!="none":
    p=tree10.P0=int(sys.argv[2]); procs=int(sys.argv[3]); t0=time.time(); v=V(p); TT=table(); tree10.LIB=tree10._lib(); say=lambda *a: print(*a,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__" and sys.argv[1]=="basis":
    F={k:candidates(k,TT) for k in (1,2,3)}; F[4],F[5]=F[2],F[1]; ch=100; J=[(p,k,500+i,ch,a,F[k][a:a+400]) for k in range(1,6) for i in range(-(-(SIZE[min(k,r-k)]+100)//ch)) for a in range(0,len(F[k]),400)]
    with Pool(procs) as po: R={x[:3]:x[3] for x in po.imap_unordered(evalat,J)}
    say("evaluated",{k:len(F[k]) for k in F}); B={}
    for k in F:
        S=sorted({q[1] for q in R if q[0]==k}); A=np.concatenate([np.concatenate([R[q] for q in sorted(R) if q[0]==k and q[1]==s]) for s in S],1); pv=gr.ech(A.T,p,False)[1]; B[k]=[F[k][i] for i in pv]; say(f"k={k}: rank {len(pv)} of {len(F[k])}"); assert len(pv)==SIZE[min(k,r-k)]
    pickle.dump(B,open("basis10_full.pkl","wb"))
if __name__=="__main__" and sys.argv[1] in ("fit","four"):
    FOUR=sys.argv[1]=="four"; init()
    if FOUR:                                                               # one of the six elements of (0,2,4,6), k = 3, depends on the others
        z=fourmass10.square_points(v,1,np.random.default_rng(1)); LAB=[(b,k,l) for b in fourmass10.REPS for k in (2,3,4) for l,_ in fourmass10.elements(v,z,b,k)[1][:5]]
    BB=pickle.load(open("basis10_full.pkl","rb")); TR=trees(p); fg=load_fgraphs(7); FT=[free_point_terms(n,[(e,m,Fraction(1))]) for e,m,*_ in fg]; cg=[c.numerator*pow(c.denominator,-1,p)%p for _,_,c,*_ in fg]
    if "small" in sys.argv: BB={k:x[:3]+x[-1:] for k,x in BB.items()}
    NC=1+sum(map(len,BB.values())); bx=boxes(n); pn=pents(n); ni={b:numerators(n,b) for b in bx}; rep=[b for b in bx if min(tuple(sorted((x+t)%n for x in b)) for t in range(n))==b]; N=(3 if FOUR else 2)*NC+(40 if "small" in sys.argv else 140); ch=10 if "small" in sys.argv else 40; N=-(-N//ch)*ch
    say(f"n=10 p={p}: f-graphs {len(fg)}, terms in the limit {sum(map(len,FT))}, boxes {len(bx)} in {len(rep)} rotation classes, pentagons {len(pn)}, invariants {[1]+[len(BB[k]) for k in BB]+[1]}, points {N}, tree orbits { {k:len(x[0]) for k,x in TR.items()} }")
    h=np.empty((len(fg),len(bx)+len(pn),N),np.uint32); C=np.empty((NC+len(LAB),N),np.uint32); nums={q:np.empty(N,U) for b in bx for q in [(b,e) for e in ni[b]]}
    with Pool(procs) as po:
        for i,(a,b,d) in enumerate(po.imap(batch,[(p,60000+i,ch) for i in range(N//ch)],chunksize=1)):
            s=slice(i*ch,(i+1)*ch); h[:,:,s]=a; C[:,s]=b
            for q in d: nums[q][s]=d[q]
    say("evaluated"); H=np.zeros(h.shape[1:],U)
    for c,x in zip(cg,h): H=(H+x.astype(U)*U(c))%v.p
    SOL={}                                                                 # {integrand: (coefficients, numerators x invariants), [(element, coefficient)]}
    if FOUR:
        ng=len(fg); res=[]
        for b in rep:
            if len(ni[b])!=3: continue
            i=bx.index(b); el=[j for j,x in enumerate(LAB) if x[0]==b]; ne=len(el); nu=3*NC; A=np.concatenate([(C[:NC]*nums[(b,e)]%v.p).astype(np.uint32) for e in ni[b]]+[C[NC+j][None] for j in el]+[H[i][None].astype(np.uint32),h[:,i]])
            E,pv=gr.ech(A.T,p,False); del A; rk=sum(c<nu for c in pv); G=E; E=E[rk:,nu:]; pe=gr.rank(E[:,:ne],p)                    # what is left modulo the rational columns
            def left(keep,c): M=E[:,keep]; return gr.rank(np.concatenate([M,E[:,[c]]],1),p)==(gr.rank(M,p) if keep else 0) if E[:,c].any() or keep else True
            ks=[LAB[j][1] for j in el]; al=list(range(ne)); F,pw=gr.ech(E[:,:ne+1],p); co=[int(F[pw.index(c),ne]) if c in pw else None for c in al] if pe==ne and left(al,ne) else None
            res.append((b,3,nu+ne,left(al,ne),nu-rk+3+ne-pe,[left(al,ne+1+g) for g in range(ng)],[LAB[j] for j in el],co))
            if co: SOL[b]=solution(G,pv,nu,((G[:,nu+ne]+v.p-sum(G[:,nu+j]*U(c)%v.p for j,c in enumerate(co))%v.p)%v.p)[:,None],p)[0],[(LAB[j],c) for j,c in zip(el,co)]
            say(f"box {b}: unknowns {nu}+{ne}, independent new elements {pe}, solvable {res[-1][3]}, free {res[-1][4]} (expected {3 if 'small' in sys.argv else 9}), controls still solvable {sum(res[-1][5])} of {ng}")
            print("   coefficients of the new elements (k, corners: value):",[(LAB[j][1],"".join(map(str,LAB[j][2][0])),"/".join(map(str,rational(c,p)))) for j,c in zip(el,co)] if co else None)
            print("   solvable without those of k = 2 / 3 / 4 / all:",[left([a for a in al if ks[a]!=k],ne) for k in (2,3,4)]+[left([],ne)],flush=True); del E,G
        print("controls: number of the",len(res),"systems without solution when the coefficient of f-graph g is changed by 1:",[sum(not x[5][g] for x in res) for g in range(ng)]); say("done"); pickle.dump((res,SOL),open(f"oneloop10four_{p}{'_small' if 'small' in sys.argv else ''}.pkl","wb")); sys.exit()
    ng=len(fg); one=[i for i,b in enumerate(bx+pn) if i>=len(bx) or len(ni[b])==1]; n1=min(N,NC+(40 if "small" in sys.argv else 140)); res=[]
    R=[H[i,:n1]*(v.inv(nums[((bx+pn)[i],ni[(bx+pn)[i]][0])][:n1]) if i<len(bx) else U(1))%v.p for i in one]; Q=[h[:,i,:n1]*(v.inv(nums[((bx+pn)[i],ni[(bx+pn)[i]][0])][:n1]) if i<len(bx) else U(1))%v.p for i in one]
    E,pv=gr.ech(np.concatenate([C[:,:n1],np.array(R,np.uint32),np.concatenate(Q).astype(np.uint32)]).T,p,False); rk=sum(c<NC for c in pv); m=len(one)
    for a,i in enumerate(one): res.append(((bx+pn)[i],1,NC,solvable(E,pv,NC,NC+a),NC-rk+1,[solvable(E,pv,NC,NC+m+a*ng+g) for g in range(ng)]))
    say(f"boxes with one numerator and pentagons: {m} systems, rank {rk} of {NC}, solvable {sum(x[3] for x in res)}")
    for i,x in zip(one,solution(E,pv,NC,E[:,NC:NC+m],p)): SOL[(bx+pn)[i]]=x,[]
    del E,Q
    for b in rep:
        if len(ni[b])!=2: continue
        i=bx.index(b); nu=2*NC; A=np.concatenate([(C*nums[(b,e)]%v.p).astype(np.uint32) for e in ni[b]]+[H[i][None].astype(np.uint32),h[:,i]]); E,pv=gr.ech(A.T,p,False); rk=sum(c<nu for c in pv)
        SOL[b]=solution(E,pv,nu,E[:,[nu]],p)[0],[]; res.append((b,2,nu,solvable(E,pv,nu,nu),nu-rk+2,[solvable(E,pv,nu,nu+1+g) for g in range(ng)])); say(f"box {b}: unknowns {nu}, solvable {res[-1][3]}, free {res[-1][4]} (expected 6), controls still solvable {sum(res[-1][5])} of {ng}"); del E,A
    print("four-mass classes left out:",[b for b in rep if len(ni[b])==3]); print("no solution for:",[x[0] for x in res if not x[3]],"; free coefficients different from 3 per numerator:",[(x[0],x[4]) for x in res if x[4]!=3*x[1]])
    print("controls: number of the",len(res),"systems without solution when the coefficient of f-graph g is changed by 1:",[sum(not x[5][g] for x in res) for g in range(ng)]); say("done"); pickle.dump((res,SOL),open(f"oneloop10_{p}{'_small' if 'small' in sys.argv else ''}.pkl","wb"))
