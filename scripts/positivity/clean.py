"""Search for a counterexample with small integers: Z, C from bidiagonal factors 2^k (k small), first row of Y moved along V = sum v_i Z_i."""
from mn import *; import pickle
def tpi(c,n):
    M=np.eye(n); it=iter(c)
    for up in (0,1):
        for s in range(n-1):
            for i in range(n-1,s,-1):
                x=2.0**next(it)
                if up: M[:,i]+=x*M[:,i-1]
                else: M[i]+=x*M[i-1]
    return M
def Q2(n,K,k1,p):
    cz,cc,v=p; Z=tpi(cz,n)[:K+4].T; Y=tpi(cc,n)[:K]@Z; V=v@Z
    if not V.any(): return None
    q0,r0=np.linalg.qr(Z); Zo=q0.copy(); r0=r0.copy()
    if np.linalg.det(Zo[:K+4])<0: Zo[:,-1]*=-1; r0[-1]*=-1
    ri=np.linalg.inv(r0); Yo=Y@ri; Vo=V@ri; q=np.linalg.qr((Yo/np.linalg.norm(Yo,axis=1)[:,None]).T)[0].T
    R=np.vstack([q,np.linalg.qr(q.T,mode='complete')[0].T[K:]])
    if np.linalg.det(R)<0: R[-1]*=-1
    B=Yo@q.T; u=np.linalg.inv(B)[:,0]; w=(Vo@R.T)[K:]
    if np.linalg.norm(w)==0: return None
    Zr=(Zo@R.T).astype(ld); y=np.zeros((K,4)); d=np.outer(u/np.linalg.norm(u),w/np.linalg.norm(w))
    b0=brs(Zr,y); s=brs(Zr,y+d)-b0
    if not (np.sign(b0)==np.sign(b0[0])).all() or abs(b0).min()<1e-12: return None
    r=-b0/s; a=1/r[r>0].min() if (r>0).any() else 0; b=-1/r[r<0].max() if (r<0).any() else 0
    if a+b<=0: return None
    W=1/(a+b); h=1e-5*W; A=fg(Zr,h*d,k1); Bb=fg(Zr,-h*d,k1); c=fg(Zr,y,k1)
    if c[2]/abs(c[0])>1e6 or c[0]*A[0]<=0 or c[0]*Bb[0]<=0: return None
    la,lb,lc=[(x[1]*d).sum()/x[0] for x in (A,Bb,c)]
    return float(((la-lb)/(2*h)-lc*lc/(K+4))*W*W)
if __name__=="__main__":
    n,K,k1,seed=map(int,sys.argv[1:5]); r=np.random.default_rng(seed); T=time.time()+45; L=n*(n-1); best=[]; ev=0; mx=5
    while time.time()<T:
        q=None
        while q is None: p=[r.integers(-2,3,L),r.integers(-2,3,L),r.integers(-5,6,n)]; q=Q2(n,K,k1,p); ev+=1
        st=0
        while st<600 and time.time()<T:
            p2=[a.copy() for a in p]
            for _ in range(r.integers(1,5)):
                w=r.integers(3); i=r.integers(len(p2[w])); p2[w][i]+= r.choice([-1,1]) if w<2 else r.integers(-6,7)
            if max(abs(p2[0]).max(),abs(p2[1]).max())>mx or abs(p2[2]).max()>99: st+=1; continue
            q2=Q2(n,K,k1,p2); ev+=1
            if q2 is not None and q2<=q: st=0 if q2<q-1e-3 else st+1; p,q=p2,q2
            else: st+=1
        best.append((q,p))
    best.sort(key=lambda a:a[0]); pickle.dump(best[:10],open("clean_%d_%d_%d_%d.pkl"%(n,K,k1,seed),"wb"))
    print((n,K,k1),"seed",seed,"evaluations",ev,"restarts",len(best),"Q:",["%.3f"%b[0] for b in best[:6]])
