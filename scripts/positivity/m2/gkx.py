import sys,math,random
from fractions import Fraction as F
from itertools import combinations
from ex import det,rpos,solve
from chk import posmat
def omega(Z,Y,b=0):
    n=len(Z);k=len(Y);br=lambda i,j:det(Y+[Z[i],Z[j]]);M={};D={}
    for e in range(1,n-1):
        i,j=(b+e)%n,(b+e+1)%n
        D[e]=br(b,i)*br(i,j)*br(j,b);M[e]=[det(Y[:s]+Y[s+1:]+[Z[b],Z[i],Z[j]]) for s in range(k)]
    s=F(0)
    for I in combinations(range(1,n-1),k):
        t=det([M[e] for e in I])**2
        for e in I:t/=D[e]
        s+=t
    return s
def load(f):
    k,n=[int(x) for x in f[1:].split("_")[:2]];l=list(map(float,open(f).read().split()));p=k+2;a=p*(n-p)+n;b=k*(n-k)+n
    x=[F(math.exp(t)).limit_denominator(10**17) for t in l[:a+b]];v=[F(t).limit_denominator(10**15) for t in l[a+b:]]
    Z=[list(c) for c in zip(*posmat(p,n,x[:a]))];C=posmat(k,n,x[a:]);mul=lambda c:[sum(q*z[j] for q,z in zip(c,Z)) for j in range(p)]
    return k,n,Z,[mul(c) for c in C],mul(v)
for f in (sys.argv[1:] if __name__=="__main__" else ()):
    k,n,Z,Y,V=load(f);sg=lambda i:(-1)**(k-1) if i==n-1 else 1
    u=[det([V]+Y[1:]+[Z[i],Z[(i+1)%n]])/det(Y+[Z[i],Z[(i+1)%n]]) for i in range(n)];w=max(u)-min(u);h=F(1,10**9)/w
    o=[omega(Z,[[p+t*q for p,q in zip(Y[0],V)]]+Y[1:]) for t in (-h,F(0),h)];assert o[1]==omega(Z,Y,2)
    l1=(o[2]-o[0])/(2*h*o[1]);l2=(o[2]-2*o[1]+o[0])/h**2/o[1]-l1**2
    print(f,"exact Q/w^2 %.4e"%float((l2-l1**2/(k+2))/w**2))
# lemma n=k+3, m=2: on the plane of Y1 the numerator is sum c_i w_i with c_i>=0. Check: N linear in Y1 and N>0 at the vertices of the polygon {w_i>=0}
rng=random.Random(2)
def dot(a,b):return sum(p*q for p,q in zip(a,b))
for k in ((2,3,4) if __name__=="__main__" else ()):
    n=k+3;ok=0
    for t in range(25):
        xs=sorted(rng.sample(range(1,30),n));Z=[[F(x)**j for j in range(k+2)] for x in xs]
        a=sorted(rng.sample(range(1,30),n));C=[[F(x)**j for x in a] for j in range(k)]
        Y=[[sum(q*z[j] for q,z in zip(c,Z)) for j in range(k+2)] for c in C]
        pv=[];R=[r[:] for r in Y[1:]]   # coordinates of the quotient by Y2..Yk: complement of a pivot set
        for r in range(k-1):
            c=next(c for c in range(k+2) if R[r][c] and c not in pv);pv.append(c)
            for q in range(k-1):
                if q!=r:
                    g=R[q][c]/R[r][c];R[q]=[x-g*y for x,y in zip(R[q],R[r])]
        id=[j for j in range(k+2) if j not in pv];E=[[F(int(j==q)) for j in range(k+2)] for q in id]
        s=[(-1)**(k-1) if i==n-1 else 1 for i in range(n)]
        w=[[s[i]*det([e]+Y[1:]+[Z[i],Z[(i+1)%n]]) for e in E] for i in range(n)]
        def N(y):
            Y1=[sum(a*e[j] for a,e in zip(y,E)) for j in range(k+2)];p=omega(Z,[Y1]+Y[1:])
            for x in w:p*=dot(x,y)
            return p
        P=[[F(rng.randint(1,99)) for _ in range(3)] for _ in range(4)]
        L,_=solve(P[:3],[N(p) for p in P[:3]]);assert dot(L,P[3])==N(P[3])      # linear
        V=0
        for i,j in combinations(range(n),2):
            x=[w[i][1]*w[j][2]-w[i][2]*w[j][1],w[i][2]*w[j][0]-w[i][0]*w[j][2],w[i][0]*w[j][1]-w[i][1]*w[j][0]]
            for q in (x,[-z for z in x]):
                if all(dot(z,q)>=0 for z in w): V+=1;assert dot(L,q)>=0
        assert V>=3;ok+=1
    print("lemma k",k,"n",n,"checked on",ok,"slices")
