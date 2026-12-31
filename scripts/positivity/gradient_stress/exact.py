from fractions import Fraction as Q
import numpy as np
from math import lcm,gcd,prod
from itertools import combinations
def q(x):
    if isinstance(x,np.integer):return Q(int(x))
    return Q(*x.as_integer_ratio()) if hasattr(x,'as_integer_ratio') else Q(x)
def ints(r):
    a=[q(x) for x in r]
    d=lcm(*(x.denominator for x in a))
    b=[x.numerator*(d//x.denominator) for x in a]
    g=gcd(*b) or 1
    return tuple(x//g for x in b),Q(d,g)
def det(M):
    n=len(M)
    if n==1:return M[0][0]
    if n==2:return M[0][0]*M[1][1]-M[0][1]*M[1][0]
    A=[list(r) for r in M]
    b=s=1
    for i in range(n-1):
        if not A[i][i]:
            j=next((k for k in range(i+1,n) if A[k][i]),None)
            if j is None:return 0
            A[i],A[j]=A[j],A[i]
            s=-s
        u=A[i];p=u[i]
        for r in A[i+1:]:
            a=r[i]
            for k in range(i+1,n):r[k]=(p*r[k]-a*u[k])//b
        b=p
    return s*A[-1][-1]
def adj(M):
    n=len(M); A=[list(r)+[int(i==j) for j in range(n)] for i,r in enumerate(M)]
    b=s=1
    for i in range(n):
        if not A[i][i]:
            j=next((k for k in range(i+1,n) if A[k][i]),None)
            if j is None:return 0,None
            A[i],A[j]=A[j],A[i]
            s=-s
        u=A[i];p=u[i]
        for j,r in enumerate(A):
            if j==i:continue
            a=r[i]
            for k in range(i+1,2*n):
                r[k]=(p*r[k]-a*u[k])//b
        b=p
    return s*b,[[s*v for v in x[n:]] for x in A]
def topnmhv(Z,Y):
    # top sector or single NMHV at any n. direct exact differentiation
    n=len(Z);K=len(Y);m=K+4
    A,f=zip(*(ints(r) for r in list(Z)+list(Y)))
    value=0;g=[[0]*m for _ in A];cache={}
    def calc(I):
        I=tuple(sorted(I))
        if I not in cache:
            D,H=adj([A[i] for i in I])
            cache[I]=(D,H)
        return I,*cache[I]
    for leg in range(n):
        ind=[(i+leg)%n for i in range(n)]
        terms=[tuple(ind)] if n==m else [(ind[0],ind[i],ind[i+1],ind[j],ind[j+1]) for i in range(1,n-3) for j in range(i+2,n-1)]
        assert K==1 or n==m
        denoms=[[tuple(T[(j+b)%m] for b in range(4))+tuple(range(n,n+K)) for j in range(m)] for T in terms]
        if all(calc(I)[1] for dd in denoms for I in dd):break
    else: raise ZeroDivisionError
    for T,dd in zip(terms,denoms):
        mat,D,H=calc(T)
        if not D: continue
        # sorted four-brackets times sign of cyclic rotation of wrapped entries
        v=Q(D**4,prod(calc(I)[1] for I in dd)) * prod(f[n:])**m
        if n==m and n%2==0:
            # consecutive wrapped rows count 1,2,3; sign product positive for all n
            pass
        value+=v
        for w,M in [(4,T)]+[(-1,I) for I in dd]:
            ids,d,a=calc(M)
            for i,j in enumerate(ids):
                factor=v*f[j]*w/d
                for c in range(m):
                    if a[c][i]:g[j][c]+=a[c][i]*factor
    return value,np.array(g,dtype=object)
def stats(ans,val,grad):
    v,z,y,e=ans
    G=np.vstack((z,y))
    r=abs(q(v)/val-1)
    dif=abs(np.vectorize(q,otypes=[object])(G)-grad)
    i=np.unravel_index(dif.argmax(),dif.shape)
    norm=float(dif.max()/abs(grad).max())
    nz=grad!=0
    rel=float((dif[nz]/abs(grad[nz])).max())
    return float(r),norm,rel,e,norm/e,tuple(map(int,i)),float(G[i]),float(grad[i])
