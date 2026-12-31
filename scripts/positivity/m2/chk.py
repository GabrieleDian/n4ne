import sys
from fractions import Fraction as F
from itertools import combinations
import math
from ex import det, kermit, local
def posmat(k,n,x):
    W=x; f=[[[F(0)]*(n-k) for _ in range(k)] for _ in range(k)]; M=[[F(int(i==j)) for j in range(n)] for i in range(k)]
    for i in range(k):
        for r in range(i,k):
            for c in range(n-k):
                s=F(0);w=x[r*(n-k)+c]
                if r==i and c==0:s+=w
                if c>0:s+=f[i][r][c-1]*w
                if r>i:s+=f[i][r-1][c]
                f[i][r][c]=s
        for j in range(n-k): M[i][k+j]=(-1)**(k-1-i)*f[i][k-1][j]
    return [[a*b for a,b in zip(r,x[k*(n-k):])] for r in M]
def exact(n,l):
    a=4*(n-4)+n;b=2*(n-2)+n; x=[F(math.exp(t)).limit_denominator(10**6) for t in l[:a+b]]; v=[F(t).limit_denominator(10**9) for t in l[a+b:]]
    Z=[list(c) for c in zip(*posmat(4,n,x[:a]))];C=posmat(2,n,x[a:])
    assert all(det([Z[i] for i in c])>0 for c in combinations(range(n),4)) and all(det([[r[i] for i in c] for r in C])>0 for c in combinations(range(n),2))
    mul=lambda c:[sum(p*z[j] for p,z in zip(c,Z)) for j in range(4)]
    Y=[mul(r) for r in C];V=mul(v)
    u=[det([V,Y[1],Z[i],Z[(i+1)%n]])/det([Y[0],Y[1],Z[i],Z[(i+1)%n]]) for i in range(n)]
    w=max(u)-min(u);h=F(1,10**8)/w
    o=[local(Z,[[p+t*q for p,q in zip(Y[0],V)],Y[1]]) for t in (-h,F(0),h)]
    l1=(o[2]-o[0])/(2*h*o[1]);l2=(o[2]-2*o[1]+o[0])/h**2/o[1]-l1**2
    return float((l2-l1**2/4)/w**2)
if __name__=="__main__":
  for f in sys.argv[1:]:
      n=int(f.split("_")[0][1:]); print(f,"exact Q/w^2 = %.4e"%exact(n,list(map(float,open(f).read().split()))))
