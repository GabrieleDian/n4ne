import glob, random; from clean import *; from math import gcd
from functools import reduce
from pos import over_Q, product, F, det
import cm
def tpI(c,n):                               # integer version: 2^k with a common factor per row/column removed
    M=[[F(int(i==j)) for j in range(n)] for i in range(n)]; it=iter(c)
    for up in (0,1):
        for s in range(n-1):
            for i in range(n-1,s,-1):
                x=F(2)**int(next(it))
                if up:
                    for r in M: r[i]+=x*r[i-1]
                else: M[i]=[a+x*b for a,b in zip(M[i],M[i-1])]
    return M
def prim(r): L=cm.lcm(*[x.denominator for x in r]); r=[int(x*L) for x in r]; g=reduce(gcd,r) or 1; return [x//g for x in r]
def data(p,n,K):
    cz,cc,v=p; Z=[list(r) for r in zip(*tpI(cz,n)[:K+4])]; C=tpI(cc,n)[:K]
    Y=[[sum(a*b for a,b in zip(c,col)) for col in zip(*Z)] for c in C]; V=[sum(int(a)*b for a,b in zip(v,col)) for col in zip(*Z)]
    return Z,C,Y,V
if __name__=="__main__":
    n,K,k1=map(int,sys.argv[1:4]); T=time.time()+22; r=np.random.default_rng(9)
    c=[x for f in glob.glob("clean_%d_%d_%d_*.pkl"%(n,K,k1)) for x in pickle.load(open(f,"rb")) if -9<x[0]<-.3]; c.sort(key=lambda a:a[0])
    cost=lambda p: abs(p[0]).sum()+abs(p[1]).sum()+.3*abs(p[2]).sum()
    pool=[p for _,p in c[:4]]; out=[]
    for a,p in enumerate(pool):
        while time.time()<T-22+22*(a+1)/len(pool):
            p2=[x.copy() for x in p]
            for _ in range(r.integers(1,4)):
                w=r.integers(3); i=r.integers(len(p2[w])); x=p2[w][i]; p2[w][i]=0 if r.random()<.5 else x+r.choice([-1,1])
            if cost(p2)<=cost(p):
                q=Q2(n,K,k1,p2)
                if q is not None and -9<q<-.12: p=p2
        out.append((cost(p),Q2(n,K,k1,p),p))
    out.sort(key=lambda a:a[0]); co,q,p=out[0]; pickle.dump(p,open("simple_%d_%d_%d.pkl"%(n,K,k1),"wb"))
    Z,C,Y,V=data(p,n,K); om=lambda t: over_Q(lambda P: product(Z,[[a+t*b for a,b in zip(Y[0],V)]]+Y[1:],k1,P))
    # exact rational function of t: denominator = product of the physical brackets
    P=[(i,j) for i in range(n) for j in range(i+2,n) if (j+1)%n!=i]
    br=lambda w: [det([w]+Y[1:]+[Z[i],Z[(i+1)%n],Z[j],Z[(j+1)%n]]) for i,j in P]; b0,bV=br(Y[0]),br(V); L=K+4; deg=len(P)-L
    sc=max(abs(b/a) for a,b in zip(b0,bV)); rr=random.Random(4); xs=[F(rr.randint(-10**4,10**4),10**4+7*i+1)*F(max(1,round(float(1/sc)*64)),64) for i in range(deg+3)]; vals=[]
    for x in xs:
        v=om(x)
        for a,b in zip(b0,bV): v*=a+x*b
        vals.append(v)
    co=[F(0)]*(deg+1)
    for i in range(deg+1):                  # Lagrange on deg+1 points, two spare points as a check
        q_=[F(1)]; d=F(1)
        for j in range(deg+1):
            if j!=i: q_=[(q_[k-1] if k else 0)-xs[j]*(q_[k] if k<len(q_) else 0) for k in range(len(q_)+1)]; d*=xs[i]-xs[j]
        for k in range(deg+1): co[k]+=vals[i]*q_[k]/d
    ok=all(sum(c*x**k for k,c in enumerate(co))==v for x,v in zip(xs[deg+1:],vals[deg+1:]))
    l1=co[1]/co[0]-sum(b/a for a,b in zip(b0,bV)); l2=2*co[2]/co[0]-(co[1]/co[0])**2+sum((b/a)**2 for a,b in zip(b0,bV)) if deg>1 else None
    crit=l2-l1*l1/L
    print((n,K,k1),"float Q %.3f"%q,"| degree check",ok,"| Omega(Y)>0:",om(0)>0,"| all entries of Z, C >0:",min(map(min,Z))>0 and min(map(min,C))>0)
    print("  EXACT  L h h''-(L+1) h'^2 has sign",'-' if crit<0 else '+',"  value of (log h)''-(log h)'^2/L = %.4g, compare (log h)'^2/L = %.4g"%(float(crit),float(l1*l1/L)))
    mod=all((-1)**(K+1)*0==0 for _ in P); sg={(b>0)==(((-1)**(K+1)>0) if j==n-1 else True) for b,(i,j) in zip(b0,P)}; print("  physical brackets with the signs of the amplituhedron:",sg)
    print("  Z^T =",[prim(c) for c in Z]); print("  C =",[prim(c) for c in C]); print("  v =",[int(x) for x in p[2]])
