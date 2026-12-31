import random
from fractions import Fraction as F
from itertools import combinations
from ex import det
from gkx import omega
rng=random.Random(4)
def flips(s):
    s=[x for x in s if x];return sum((a>0)!=(b>0) for a,b in zip(s,s[1:]))
def inside(Z,Y):
    n=len(Z);k=len(Y);br=lambda i,j:det(Y+[Z[i],Z[j]])
    w=[br(i,i+1) for i in range(n-1)]+[(-1)**(k-1)*br(n-1,0)]
    return all(x>0 for x in w) and flips([br(0,j) for j in range(1,n)])==k
def go(k,n,I,tries=20000):
    got=0
    for t in range(tries):
        xs=sorted(rng.sample(range(1,25),n));Z=[[F(x)**j for j in range(k+2)] for x in xs]
        rows=[[sum(F(c)*Z[i][j] for c,i in zip(cs,I)) for j in range(k+2)] for cs in [[rng.randint(-9,9) for _ in I] for _ in range(k)]]
        V=rows[0];Y1=[sum(F(rng.randint(-9,9))*Z[i][j] for i in range(n)) for j in range(k+2)]
        for s in (1,-1):
            Y=[[s*a for a in Y1]]+rows[1:]
            if not inside(Z,Y):continue
            for sv in (1,-1):
                T=[0,1,2,4,8,64,1024]
                pts=[[[a+sv*u*b for a,b in zip(Y[0],V)]]+Y[1:] for u in T]
                if all(inside(Z,p) for p in pts):
                    o=[omega(Z,p) for p in pts];got+=1
                    if got<=4:print(k,n,[i+1 for i in I],"Omega(t)/Omega(0), t=",T,":",["%.4g"%float(x/o[0]) for x in o])
        if got>=4:return
    print(k,n,[i+1 for i in I],"lines found",got)
if __name__=="__main__":
    go(3,7,(1,3,5)); go(3,6,(1,3,5)); go(2,6,(1,3)); go(2,5,(1,3)); go(4,9,(1,3,5,7),8000)
