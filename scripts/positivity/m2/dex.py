import sys,math,random
from fractions import Fraction as F
from itertools import combinations
from ex import det
from chk import posmat
def density(Z,Y,al,den=None):
    """exact mu(w0), w0=sum al_i w_i/<Y w_i>, on the plane of Y1 at fixed Y2; k=m=2"""
    n=len(Z);y0,Y2=Y;pv=next(j for j in range(4) if Y2[j]);id=[j for j in range(4) if j!=pv]
    e=lambda q:[F(int(j==q)) for j in range(4)]
    lin=lambda f:[f(e(q)) for q in id]; dot=lambda a,b:sum(p*q for p,q in zip(a,b))
    y=[y0[j]-y0[pv]/Y2[pv]*Y2[j] for j in id]
    w=[lin(lambda x:(-1 if i==n-1 else 1)*det([x,Y2,Z[i],Z[(i+1)%n]])) for i in range(n)]
    assert all(dot(a,y)>0 for a in w)
    w0=[sum(al[i]*w[i][q]/dot(w[i],y) for i in range(n)) for q in range(3)]
    bb=lambda P,i:det([P,Z[i-1],Z[i],Z[i+1]])
    T=[]
    for i in range(1,n-1):
        for j in range(i+1,n-1):
            c=-det([Z[n-1],Z[0],Z[i],Z[j]]);L=lin(lambda x:c*(bb(x,i)*bb(Y2,j)-bb(Y2,i)*bb(x,j)));assert dot(L,y)>0
            drop=[i-1,i,j-1,j];lam=None
            if j==i+1:lam=dot(L,y)/dot(w[i],y);assert all(p==lam*q for p,q in zip(L,w[i]))
            T.append((L,lam,[k for k in range(n-1) if k not in drop]))
    def Nu(x):
        s=F(0)
        for L,lam,r in T:
            p=lam if lam is not None else dot(L,x)
            for k in r:p*=dot(w[k],x)
            s+=p
        return s
    p=next(j for j in range(3) if w0[j]);E=[]
    for j in range(3):
        if j!=p:v=[F(0)]*3;v[j]=F(1);v[p]=-w0[j]/w0[p];E.append(v)
    s0=dot(w0,y);cc=[a/s0 for a in y];S=A=F(0)
    for i in range(n):
        a=dot(w[i],E[0])
        if a<=0:continue
        for j in range(n):
            if j==i:continue
            b=dot(w[j],E[1])-dot(w[j],E[0])*dot(w[i],E[1])/a;g=dot(w[j],cc)-dot(w[j],E[0])*dot(w[i],cc)/a
            u2=-g/b
            if u2>=0:continue
            u1=-(dot(w[i],cc)+dot(w[i],E[1])*u2)/a
            x=[cc[q]+u1*E[0][q]+u2*E[1][q] for q in range(3)]
            r=Nu(x)/(a*b)
            for k in range(n):
                if k not in(i,j):r/=dot(w[k],x)
            S+=r;A+=abs(r)
    return S,A
def load(f):
    n=int(f.split("_")[0][1:]);l=list(map(float,open(f).read().split()));x=[F(math.exp(t)).limit_denominator(10**17) for t in l]
    a=4*(n-4)+n;b=2*(n-2)+n;Z=[list(c) for c in zip(*posmat(4,n,x[:a]))];C=posmat(2,n,x[a:]);return Z,[[sum(p*z[j] for p,z in zip(c,Z)) for j in range(4)] for c in C],x[a+b:]
if __name__=="__main__":
    for f in sys.argv[1:]:
        S,A=density(*load(f));print(f,"exact mu %.3e  mu/sum|terms| %.3e"%(S,S/A))
