"""Complete monotonicity along the lines of the Grassmannian. g(s)=Omega(Y1+s Y2), Y1,Y2 the two ends (on the boundary) of a chord of the
geometry through Y in a rank-one direction. g = N/prod(b1+s b2); g is CM on s>0 iff mu(x)=sum_j Res_j exp(-a_j x) >= 0, a_j=b1/b2."""
import sys, time, numpy as np
from pos import *
from collections import Counter, defaultdict
from decimal import Decimal as Dc, getcontext
from n4ne.field import primes
getcontext().prec=80
def rec(x,m):
    a,b,r,t=m,x%m,0,1
    while 2*b*b>m: q=a//b; a,b,r,t=b,a-q*b,t,r-q*t
    if t<0: b,t=-b,-t
    return F(b,t) if t and 2*t*t<=m else None
def interp(xs,ys,p):                     # coefficients of the interpolating polynomial mod p
    n=len(xs); c=[0]*n; master=[1]
    for x in xs: master=[((master[i-1] if i else 0)-x*(master[i] if i<len(master) else 0))%p for i in range(len(master)+1)]
    for x,y in zip(xs,ys):
        q=[0]*n; r=0
        for i in range(n,0,-1): r=(master[i]+x*r)%p; q[i-1]=r
        d=0
        for i in reversed(range(n)): d=(d*x+q[i])%p
        w=y*pow(d,-1,p)%p
        for i in range(n): c[i]=(c[i]+w*q[i])%p
    return c
def chord(Z,Y,rng,loopAB=None):
    """ends of the maximal chord; poles as lists (b1,b2)"""
    n=len(Z); K=len(Y)
    if K>1:                               # a generic basis of the same plane, determinant one
        for _ in range(4):
            i,j=rng.sample(range(K),2); c=rng.choice([-2,-1,1,2]); Y[i]=[a+c*b for a,b in zip(Y[i],Y[j])]
    V=[0]*len(Z[0])
    for z in Z: c=rng.randint(-997,997); V=[a+c*b for a,b in zip(V,z)]
    rest=Y[1:]; br=lambda v,i,j: det([v]+rest+[Z[i],Z[(i+1)%n],Z[j],Z[(j+1)%n]])
    P=[(i,j) for i in range(n) for j in range(i+2,n) if (j+1)%n!=i]
    b0=[br(Y[0],i,j) for i,j in P]; bV=[br(V,i,j) for i,j in P]
    if loopAB: b0+=[det(Y+loopAB+[Z[i],Z[(i+1)%n]]) for i in range(n)]; bV+=[det([V]+rest+loopAB+[Z[i],Z[(i+1)%n]]) for i in range(n)]
    sg=[1 if b>0 else -1 for b in b0]; b0=[abs(b) for b in b0]; bV=[s*b for s,b in zip(sg,bV)]
    up=[-b/v for b,v in zip(b0,bV) if v<0]; dn=[-b/v for b,v in zip(b0,bV) if v>0]
    e2=(F(1),min(up)) if up else (F(0),F(1)); e1=(F(1),max(dn)) if dn else (F(0),F(-1))
    b1=[e1[0]*b+e1[1]*v for b,v in zip(b0,bV)]; b2=[e2[0]*b+e2[1]*v for b,v in zip(b0,bV)]
    return Y,V,e1,e2,b1,b2
def numerator(Z,Y,V,e1,e2,b1,b2,k1,AB=None):
    K=len(Y); npt=max(1,len(b1)-(K+4)+1)
    xs=[7+13*i for i in range(npt+1)]      # one extra point: the degree must come out
    x=[0]*(npt+1); m=1; last=None; cnt=0; nxt=4
    for p in primes(2**62):
        cnt+=1
        f=lambda q: q.numerator*pow(q.denominator,-1,p)%p
        rows=[]
        for s in xs:
            c0,c1=f(e1[0]+s*e2[0]),f(e1[1]+s*e2[1]); rows.append([(c0*a+c1*b)%p for a,b in zip(Y[0],V)])
        Yp=np.array([[r]+[[a%p for a in q] for q in Y[1:]] for r in rows],dtype=np.uint64)
        Zp=np.array([[[a%p for a in z] for z in Z]]*len(xs),dtype=np.uint64)
        kw={} if AB is None else dict(loop=np.array([[[a%p for a in z] for z in AB]]*len(xs),dtype=np.uint64))
        vals=product(Zp,Yp,k1,p,**kw); fb=[(f(a),f(b)) for a,b in zip(b1,b2)]; ys=[]
        for s,v in zip(xs,vals):
            for a,b in fb: v=v*(a+s*b)%p
            ys.append(v)
        c=interp(xs,ys,p)
        x=[u+m*((w-u)*pow(m,-1,p)%p) for u,w in zip(x,c)]; m*=p
        if last is not None and None not in last and all((u.numerator-w*u.denominator)%p==0 for u,w in zip(last,c)): return last
        if cnt<nxt and last is not None: continue
        nxt=cnt*1.2; last=[rec(u,m) for u in x]
        if m.bit_length()>62*900: raise ArithmeticError("height")
def laplace(N,b1,b2):
    ev=lambda c,s: sum((a*s**i for i,a in enumerate(c)),F(0))
    pol=[(a/b,b) for a,b in zip(b1,b2) if b]; const=F(1)
    for a,b in zip(b1,b2):
        if not b: const*=a
    out=[]
    for j,(a,b) in enumerate(pol):
        d=const*b
        for i,(a2,bb) in enumerate(pol):
            if i!=j: d*=(a2-a)*bb
        out.append((a,ev(N,-a)/d))
    return out
D=lambda q: Dc(q.numerator)/Dc(q.denominator)
def mu_min(res):
    """min over x of mu(x)/sum|terms|, on a logarithmic grid; the exponentials in 80 digits"""
    r=[(D(a),D(c)) for a,c in res]; pos_=[a for a,_ in r if a>0]; lo,hi=min(pos_),max(pos_); worst=(Dc(9),None)
    x=Dc(1)/hi/50; end=40/lo; N=160; q=(end/x)**(Dc(1)/N)
    for _ in range(N+1):
        t=[c*(-a*x).exp() for a,c in r]; v=sum(t)/sum(abs(y) for y in t)
        if v<worst[0]: worst=(v,x*lo)
        x*=q
    return worst
def tree_point(n,K,rng):                 # the amplituhedron: Y = C Z, both positive
    Z=[list(r) for r in zip(*tp(K+4,n,rng))]; return Z,mul(tp(K,n,rng),Z)
