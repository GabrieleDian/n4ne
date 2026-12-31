"""Arithmetic mod p < 2^31 on arrays whose LAST axis runs over kinematic points (a matrix is an object [row][col] -> array)."""
import numpy as np
U=np.uint64
class V:
    def __init__(s,p):
        if p%4!=3 or p>=2**31: raise ValueError("p = 3 mod 4, below 2^31")
        s.p=U(p); s.pi=p
    def mul(s,a,b): return a*b%s.p
    def add(s,a,b): return (a+b)%s.p
    def sub(s,a,b): return (a+s.p-b)%s.p
    def neg(s,a): return (s.p-a)%s.p
    def pw(s,a,e):
        r=np.ones_like(a); 
        while e:
            if e&1: r=r*a%s.p
            a=a*a%s.p; e>>=1
        return r
    def inv(s,a):
        if not np.all(a): raise ZeroDivisionError
        return s.pw(a,s.pi-2)
    def dot(s,xs,ys):
        t=np.zeros_like(xs[0])
        for x,y in zip(xs,ys): t=(t+x*y%s.p)%s.p
        return t
    def matmul(s,A,B):                       # arrays (r,m,N),(m,c,N)
        t=np.zeros((A.shape[0],B.shape[1],A.shape[2]),U)
        for m in range(A.shape[1]): t=(t+A[:,m,None,:]*B[None,m,:,:]%s.p)%s.p
        return t
    def rref(s,A):
        """Row reduction of (r,c,N) with generic pivots (an entry is zero at all points or treated as nonzero at all)."""
        A=A.copy(); piv=[]; r=0
        for c in range(A.shape[1]):
            q=[i for i in range(r,A.shape[0]) if np.any(A[i,c])]
            if not q: continue
            q0=next((i for i in q if np.all(A[i,c])),None)
            if q0 is None: raise ZeroDivisionError("special point")
            if q0!=r: A[[r,q0]]=A[[q0,r]]
            A[r]=A[r]*s.inv(A[r,c])%s.p
            for i in range(A.shape[0]):
                if i!=r and np.any(A[i,c]): A[i]=s.sub(A[i],A[r]*A[i,c]%s.p)
            piv.append(c); r+=1
            if r==A.shape[0]: break
        return A[:r],piv
    def rank(s,A): return 0 if A.shape[0]==0 or A.shape[1]==0 else len(s.rref(A)[1])
    def null(s,A):
        """Basis (rows) of {x : A x = 0}, A (r,c,N)."""
        R,piv=s.rref(A); c=A.shape[1]; free=[j for j in range(c) if j not in piv]
        out=np.zeros((len(free),c,A.shape[2]),U)
        for a,f in enumerate(free):
            out[a,f]=1
            for i,q in enumerate(piv): out[a,q]=s.neg(R[i,f])
        return out
    def det(s,A):
        A=A.copy(); n=A.shape[0]; d=np.ones(A.shape[2],U)
        for c in range(n):
            q=next((i for i in range(c,n) if np.all(A[i,c])),None)
            if q is None:
                if any(np.any(A[i,c]) for i in range(c,n)): raise ZeroDivisionError("special point")
                return np.zeros_like(d)
            if q!=c: A[[c,q]]=A[[q,c]]; d=s.neg(d)
            d=d*A[c,c]%s.p; iv=s.inv(A[c,c])
            for i in range(c+1,n):
                if np.any(A[i,c]): A[i,c:]=s.sub(A[i,c:],A[c,c:]*(A[i,c]*iv%s.p)%s.p)
        return d
    def sqrt(s,a):                            # p = 3 mod 4
        r=s.pw(a,(s.pi+1)//4); return r,(r*r%s.p==a)

def det0(A,p):
    """Division-free determinant (Laplace along rows), for batches that mix matrices with different zero patterns."""
    import itertools
    n=A.shape[0]; P=U(p); m={(j,):A[n-1,j] for j in range(n)}
    for r in range(n-2,-1,-1):
        new={}
        for S in itertools.combinations(range(n),n-r):
            t=np.zeros(A.shape[2:],U)
            for q,j in enumerate(S):
                x=A[r,j]*m[S[:q]+S[q+1:]]%P; t=(t+(P-x if q%2 else x))%P
            new[S]=t
        m=new
    return m[tuple(range(n))]
