from gr import *; import sys, time, random
def cyc(n,K):
    top=K+3; fr=list(range(-top,top+1,2))        # half-frequencies; lowest K first
    fr=sorted({abs(a) for a in fr}); cols=[]
    for a in fr:
        t=np.arange(1,n+1)*np.pi*a/n
        cols+= [np.cos(t)] if a==0 else [np.cos(t),np.sin(t)]
    return np.array(cols,dtype=ld).T
def brs(Z,y):
    K=Z.shape[1]-4; z=(Z[:,K:]-Z[:,:K]@y).astype(float); n=len(z); s=[]
    for i in range(n):
        for j in range(i+2,n):
            if (j+1)%n==i: continue
            q=np.linalg.det(np.array([z[i],z[i+1],z[j],z[(j+1)%n]])); s.append(q*((-1)**(K+1) if j==n-1 else 1))
    return np.array(s)
SG=[1]
def func(Z,y,k1,mode,sg):
    v,g,m=fg(Z,y,k1); K=len(y); n=len(Z)
    v,g=ld(SG[0])*v,ld(SG[0])*g                     # SG: the sign of Omega at the starting point
    if not v>0: return None
    f=np.log(v); G=g/v
    if mode=="C":
        w=Z[:,:K]; z=(Z[:,K:]-w@y).astype(float)
        for i in range(n):
            ix=[(i+a)%n for a in range(4)]; M=z[ix]; f+=ld(K+4)/n*np.log(abs(np.linalg.det(M))); G=G-ld(K+4)/n*(w[ix].T@np.linalg.inv(M).T)
    return f,G
def minimise(Z,y,k1,mode,itm=400):
    b0=brs(Z,y); sg=np.sign(b0); cur=func(Z,y,k1,mode,sg); H=np.eye(y.size); 
    if cur is None: return None
    for it in range(itm):
        f,G=cur; g=G.astype(float).ravel()
        if np.linalg.norm(g)<1e-11: break
        d=-H@g
        if d@g>=0: H=np.eye(y.size); d=-g
        t=1.; ok=False
        while t>1e-14:
            y2=y+t*d.reshape(y.shape); b=brs(Z,y2)
            if (np.sign(b)==sg).all():
                new=func(Z,y2,k1,mode,sg)
                if new and new[0]<=f+1e-4*t*(d@g): ok=True; break
            t/=2
        if not ok: break
        s=t*d; u=(new[1]-G).astype(float).ravel(); y=y2; cur=new
        if s@u>1e-300:
            r=1/(s@u); I=np.eye(len(s)); H=(I-r*np.outer(s,u))@H@(I-r*np.outer(u,s))+r*np.outer(s,s)
    return y,cur[0],np.linalg.norm(cur[1].astype(float)),it
def hess(Z,y,k1,mode):
    h=1e-6; m=y.size; H=np.zeros((m,m))
    for a in range(m):
        e=np.zeros(m); e[a]=h; e=e.reshape(y.shape); H[a]=((func(Z,y+e,k1,mode,0)[1]-func(Z,y-e,k1,mode,0)[1])/(2*h)).astype(float).ravel()
    return np.linalg.eigvalsh((H+H.T)/2)
def rtp(k,n,r):
    M=np.eye(n)
    for up in (0,1):
        for s in range(n-1):
            for i in range(n-1,s,-1):
                c=np.exp(r.normal(0,1))
                if up: M[:,i]+=c*M[:,i-1]
                else: M[i]+=c*M[i-1]
    return M[:k]
if __name__=="__main__":
    n,K,k1,mode,seed=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]); r=np.random.default_rng(seed); T=time.time()+30
    Z=cyc(n,K); y0=np.zeros((K,4)); SG[0]=float(np.sign(fg(Z,y0,k1)[0])); c=func(Z,y0,k1,mode,0)
    print((n,K,k1),mode,"CYCLIC Z: |grad| at the cyclic point %.1e, Hessian eigenvalues"%np.linalg.norm(c[1].astype(float)),np.round(hess(Z,y0,k1,mode),3))
    res=[]
    while time.time()<T and len(res)<40:
        C=rtp(K,n,r); Y=C@Z.astype(float); 
        if abs(np.linalg.det(Y[:,:K]))<1e-9: continue
        y=np.linalg.solve(Y[:,:K],Y[:,K:])
        q=minimise(Z,y,k1,mode)
        if q: res.append(q)
    conv=[q for q in res if q[2]<1e-6]
    print("   starts",len(res),"converged",len(conv),"distinct minima (F, |y|):",sorted({(round(float(q[1]),7),round(float(np.linalg.norm(q[0])),5)) for q in conv})[:6],"F(cyclic) %.7f"%float(c[0]))
    from collections import Counter
    T=time.time()+14; spread=[]
    while time.time()<T:
        Zg=rtp(K+4,n,r).T; Zg=np.linalg.qr(Zg)[0]; vals=[]
        for _ in range(5):
            Yt=rtp(K,n,r)@Zg
            R=np.linalg.qr(Yt.T,mode='complete')[0].T
            if not vals: R0=R
            if np.linalg.det(R0)<0: R0[-1]*=-1
            Zr=(Zg@R0.T).astype(ld); w=Yt@R0.T
            if abs(np.linalg.det(w[:,:K]))<1e-9: continue
            y=np.linalg.solve(w[:,:K],w[:,K:]); SG[0]=float(np.sign(fg(Zr,y,k1)[0])); q=minimise(Zr,y,k1,"C")
            if q and q[2]<1e-5: vals.append(float(q[1]))
        if len(vals)>1: spread.append((max(vals)-min(vals),len(vals)))
    print("   GENERIC Z: %d matrices, starts that converged %s, largest difference between their minima %.1e"%(len(spread),dict(Counter(b for _,b in spread)),max([a for a,_ in spread] or [0])))
