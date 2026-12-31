"""exact: numerator of Omega_{2,2,n} in the basis w_i=<Y i i+1>"""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement as cwr
import random
def det(A):
    A=[list(map(F,r)) for r in A];d=F(1);n=len(A)
    for c in range(n):
        q=next((r for r in range(c,n) if A[r][c]),None)
        if q is None: return F(0)
        if q!=c: A[c],A[q]=A[q],A[c];d=-d
        d*=A[c][c]
        for r in range(c+1,n):
            f=A[r][c]/A[c][c]
            if f: A[r]=[x-f*y for x,y in zip(A[r],A[c])]
    return d
def solve(M,b):
    """one solution + nullspace of M x=b (rows)"""
    m=len(M);n=len(M[0]);A=[list(r)+[v] for r,v in zip(M,b)];piv=[];r=0
    for c in range(n):
        q=next((i for i in range(r,m) if A[i][c]),None)
        if q is None: continue
        A[r],A[q]=A[q],A[r];p=A[r][c];A[r]=[x/p for x in A[r]]
        for i in range(m):
            if i!=r and A[i][c]:
                f=A[i][c];A[i]=[x-f*y for x,y in zip(A[i],A[r])]
        piv.append(c);r+=1
    if any(A[i][n] for i in range(r,m)): return None,None
    x=[F(0)]*n
    for i,c in enumerate(piv): x[c]=A[i][n]
    ns=[]
    for c in range(n):
        if c in piv: continue
        v=[F(0)]*n;v[c]=F(1)
        for i,p in enumerate(piv): v[p]=-A[i][c]
        ns.append(v)
    return x,ns
def kermit(Z,Y):
    n=len(Z);A,B=Y;s=F(0)
    t=[None]+[(det([A,Z[0],Z[i],Z[i+1]]),det([B,Z[0],Z[i],Z[i+1]])) for i in range(1,n-1)]
    w=lambda i,j:det([A,B,Z[i],Z[j]])
    for i in range(1,n-1):
        for j in range(i+1,n-1):
            N=t[i][0]*t[j][1]-t[i][1]*t[j][0]
            s+=N*N/(w(0,i)*w(i,i+1)*w(0,i+1)*w(0,j)*w(j,j+1)*w(0,j+1))
    return s
def local(Z,Y):
    """X=(n 1): only positive terms, no spurious pole"""
    n=len(Z);A,B=Y;s=F(0);w=lambda i,j:det([A,B,Z[i],Z[j]])
    b=lambda P,i:det([P,Z[i-1],Z[i],Z[i+1]])
    for i in range(1,n-1):
        for j in range(i+1,n-1):
            s+=(b(A,i)*b(B,j)-b(B,i)*b(A,j))*det([Z[n-1],Z[0],Z[i],Z[j]])/(w(n-1,0)*w(i-1,i)*w(i,i+1)*w(j-1,j)*w(j,j+1))
    return s
def rpos(n,rng):
    xs=sorted(rng.sample(range(1,40),n)); g=[F(rng.randint(1,9)) for _ in xs]
    # moment curve times a random positive (row) twist by totally positive column operations
    Z=[[s*F(x)**k for k in range(4)] for x,s in zip(xs,g)]
    for i in range(1,n):   # add positive multiple of the previous row vector: preserves positivity
        c=F(rng.randint(0,5),3); Z[i]=[a+c*b for a,b in zip(Z[i],Z[i-1])]
    return Z
if __name__=="__main__":
    rng=random.Random(3)
    for n in (5,6):
      for trial in range(4):
        Z=rpos(n,rng); assert all(det([Z[i] for i in c])>0 for c in combinations(range(n),4))
        mon=list(cwr(range(n),n-4)); M=[];b=[]
        for _ in range(len(mon)+6):
            Y=[[F(rng.randint(-9,9)) for _ in range(4)] for _ in range(2)]
            w=[det(Y+[Z[i],Z[(i+1)%n]]) for i in range(n)]
            if n: w[-1]=-w[-1]      # <Y 1 n> > 0 for k=2
            try: O=kermit(Z,Y)
            except ZeroDivisionError: continue
            if trial==0 and _<2: print("local/kermit",local(Z,Y)/O)
            p=F(1)
            for x in w:p*=x
            row=[]
            for m in mon:
                q=F(1)
                for a in m:q*=w[a]
                row.append(q)
            M.append(row);b.append(O*p)
        x,ns=solve(M,b)
        if x is None: print(n,"not in the span");continue
        if n==5:
            br=lambda *I:det([Z[i%5] for i in sorted(k%5 for k in I)])
            print(5,[float(v) for v in x],"ratio to <i i+2 i+3 i+4><i+1 i+2 i+3 i+4>:",[str(v/(br(i,i+2,i+3,i+4)*br(i+1,i+2,i+3,i+4))) for i,v in enumerate(x)],len(ns))
        else:
            P=ns[0]; ia=[mon.index((a,a)) for a in range(6)]
            lam=[-x[k]/P[k] if P[k] else None for k in ia]
            print(6,"nullity",len(ns),"lambda killing each diagonal:",[None if l is None else float(l) for l in lam])
            l=lam[0]; 
            if l is not None: print("   coefficients at lambda_0:",{m:float(u+l*v) for m,u,v in zip(mon,x,P)})
