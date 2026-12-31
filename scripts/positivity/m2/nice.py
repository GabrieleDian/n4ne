
from fractions import Fraction as F
from itertools import product as P, combinations
import random
from ex import det,solve
from gkx import omega
from vert import inside
def line(Z,Y,V,sg=1):
    n=len(Z);k=len(Y)
    at=lambda t:[[a+t*b for a,b in zip(Y[0],V)]]+Y[1:]
    s=lambda i:(-1)**(k-1) if i==n-1 else 1
    w=[(s(i)*det(Y+[Z[i],Z[(i+1)%n]]),s(i)*det([V]+Y[1:]+[Z[i],Z[(i+1)%n]])) for i in range(n)]
    D=n-(k+2);ts=[F(j) for j in range(D+3)]
    N=[]
    for t in ts:
        p=omega(Z,at(t))
        for a,b in w:p*=a+b*t
        N.append(p)
    c,_=solve([[t**j for j in range(D+1)] for t in ts],N)
    return w,c
if __name__=="__main__":
    k,n=3,7;Z=[[F(x)**j for j in range(5)] for x in range(-3,4)]
    rng=random.Random(1);best=None
    for t in range(8000):
        cs=[[rng.randint(-3,3) for _ in range(3)] for _ in range(2)]
        # V, Y2, Y3 span (Z2,Z4,Z6)
        r=[rng.randint(-3,3) for _ in range(3)]
        if det([r]+cs)==0:continue
        rows=[[sum(F(c)*Z[i][j] for c,i in zip(q,(1,3,5))) for j in range(5)] for q in [r]+cs]
        y=[F(rng.randint(-4,4)) for _ in range(5)]
        Y=[y]+rows[1:]
        if not inside(Z,Y) or not all(inside(Z,[[a+u*b for a,b in zip(y,rows[0])]]+rows[1:]) for u in (1,50,10**6)):continue
        size=sum(map(abs,r+cs[0]+cs[1]))+sum(map(abs,y))
        if best is None or size<best[0]:best=(size,r,cs,y,Y,rows[0])
    _,r,cs,y,Y,V=best;w,c=line(Z,Y,V)
    print("Z_i=(1,x..x^4), x=-3..3; V,Y2,Y3 coefficients on Z2,Z4,Z6:",r,cs,"Y1=",[int(a) for a in y])
    print("w_i(t):",[(str(a),str(b)) for a,b in w]);print("N(t) coefficients:",[str(a) for a in c])
