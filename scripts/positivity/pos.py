import sys, random, itertools, time
from fractions import Fraction as F
from math import lcm
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'src'))
from n4ne import over_Q, product
def tp(k,n,rng):
    # first k rows of a totally positive n x n matrix (product of elementary bidiagonals)
    M=[[int(i==j) for j in range(n)] for i in range(n)]
    for up in (0,1):
        for s in range(n-1):
            for i in (range(n-1,s,-1)):
                c=rng.choice([1,1,2,3,5])
                if up:   # column op: col i += c col i-1
                    for r in M: r[i]+=c*r[i-1]
                else:    # row op
                    M[i]=[a+c*b for a,b in zip(M[i],M[i-1])]
    return M[:k] if k else []
def det(A):
    A=[[F(x) for x in r] for r in A]; n=len(A); d=F(1)
    for c in range(n):
        p=next((r for r in range(c,n) if A[r][c]),None)
        if p is None: return F(0)
        if p!=c: A[c],A[p]=A[p],A[c]; d=-d
        d*=A[c][c]
        for r in range(c+1,n):
            f=A[r][c]/A[c][c]
            if f: A[r]=[x-f*y for x,y in zip(A[r],A[c])]
    return d
def null(A):   # basis of {v: A v=0}, integer rows
    A=[[F(x) for x in r] for r in A]; m=len(A); n=len(A[0]); piv=[]; r=0
    for c in range(n):
        p=next((i for i in range(r,m) if A[i][c]),None)
        if p is None: continue
        A[r],A[p]=A[p],A[r]; q=A[r][c]; A[r]=[x/q for x in A[r]]
        for i in range(m):
            if i!=r and A[i][c]: f=A[i][c]; A[i]=[x-f*y for x,y in zip(A[i],A[r])]
        piv.append(c); r+=1
        if r==m: break
    out=[]
    for f in [c for c in range(n) if c not in piv]:
        v=[F(0)]*n; v[f]=F(1)
        for i,c in enumerate(piv): v[c]=-A[i][f]
        L=lcm(*[x.denominator for x in v]); out.append([int(x*L) for x in v])
    return out
def mul(A,B): return [[sum(a*b for a,b in zip(r,c)) for c in zip(*B)] for r in A]
def sample(n,f,rng,loop):
    """z (4 x n) = positive Z~ projected through Y~=C Z~, C positive f x n; loop AB = D Z~ with (D;C) positive."""
    Zt=[list(r) for r in zip(*tp(f+4,n,rng))]          # n x (f+4), positive
    CD=tp(f+2,n,rng)                                   # nested minors positive; (C;D) positive
    # C = first f rows, D = last two: minors of first f rows and of all f+2 rows are positive
    C,Dm=CD[:f],CD[f:]
    Yt=mul(C,Zt) if f else []
    AB=mul(Dm,Zt)
    if f:
        P=null(Yt)                                     # 4 x (f+4) projecting out Y~
    else: P=[[int(i==j) for j in range(4)] for i in range(4)]
    z=[[sum(a*b for a,b in zip(p,r)) for p in P] for r in Zt]
    ab=[[sum(a*b for a,b in zip(p,r)) for p in P] for r in AB]
    if det(z[:4])<0:
        for r in z+ab: r[0]=-r[0]
    return z,ab
def flips(s):
    s=[x for x in s if x]; return sum(1 for a,b in zip(s,s[1:]) if (a>0)!=(b>0))
def data(z,ab):
    n=len(z); b=lambda *i: det([z[j] for j in i]); 
    f=flips([b(0,1,2,i) for i in range(3,n)])
    phys=all(b(i,i+1,j,j+1)>0 for i in range(n-1) for j in range(i+2,n-1))
    tw={(b(i,i+1,n-1,0)>0) for i in range(1,n-2)}
    lf=flips([det(ab+[z[0],z[i]]) for i in range(1,n)])
    lp=all(det(ab+[z[i],z[i+1]])>0 for i in range(n-1))
    return f,phys,tw,lf,lp
def lift(z,ab):
    """Y (K x n), Z = 1_n, with <Y ijkl> = c (ijkl), c > 0; loop vectors as rows of length n"""
    n=len(z); Y=null([list(c) for c in zip(*z)]); K=len(Y); I=[[int(i==j) for j in range(n)] for i in range(n)]
    s=det(Y+I[:4]); assert s
    if (s>0)!=(det(z[:4])>0): Y[0]=[-x for x in Y[0]]
    # ab = combination of z: solve ab = x z with x supported on 1..4
    base=z[:4]; d=det(base)
    X=[]
    for v in ab:
        co=[det(base[:i]+[v]+base[i+1:])/d for i in range(4)]
        L=lcm(*[c.denominator for c in co]); X.append([int(c*L) for c in co]+[0]*(n-4))
    return I,Y,X
