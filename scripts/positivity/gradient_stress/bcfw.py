from exact import *
from functools import lru_cache
def value(Z,Y,k1=0):
    # integer homogeneous ambient coordinates. use signed minors to obtain
    # components of each five-point relation in the Y basis.
    n=len(Z);K=len(Y)
    T=tuple(ints(r)[0] for r in Z)
    P,F=zip(*(ints(r) for r in Y))
    @lru_cache(None)
    def br(t):return det(P+t)
    @lru_cache(None)
    def factor(t):
        den=prod(br(t[:i]+t[i+1:]) for i in range(5))
        num=tuple(det(P[:i]+P[i+1:]+t) for i in range(K))
        return den,num
    def intersect(a,b,c,d,e):
        x,y=br((b,c,d,e)),br((a,c,d,e))
        r=tuple(x*u-y*v for u,v in zip(a,b))
        g=gcd(*r) or 1
        return tuple(j//g for j in r)
    def terms(T,k):
        m=len(T)
        if k==0:yield 1,();return
        if k>m-4:return
        yield from terms(T[:-1],k)
        for j in range(1,m-3):
            cuts=[(l,k-1-l) for l in range(k) if l<=max(0,j-2) and k-1-l<=max(0,m-j-4)]
            if not cuts: continue
            a,b,c,d,e=T[j:j+2]+T[-2:]+T[:1]
            den,num=factor((a,b,c,d,e))
            I=intersect(a,b,c,d,e) if k>1 else None
            J=intersect(c,d,e,a,b) if k>1 else None
            for l,r in cuts:
                for x,L in terms(T[:j+1]+(I,),l):
                    for y,R in terms((I,)+T[j+1:-1]+(J,),r):
                        yield x*y*den,(num,)+L+R
    for s in range(n):
        U=T[s:]+T[:s]
        A=list(terms(U,k1)); B=A if k1*2==K else list(terms(U,K-k1))
        if all(x for x,_ in A+B):break
    else: raise ZeroDivisionError
    return sum(Q(det(L+R)**4,x*y) for x,L in A for y,R in B)*prod(F)**(4+K)
def diff(Z,Y,k1,U,V,h=Q(1,10**18)):
    def add(A,B,t):return [[q(x)+t*q(y) for x,y in zip(r,s)] for r,s in zip(A,B)]
    def f(t):return value(add(Z,U,t),add(Y,V,t),k1)
    return (f(h)-f(-h))/(2*h)
