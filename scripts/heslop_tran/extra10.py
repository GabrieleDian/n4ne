"""The k = 3 invariants at n = 10 that gluing (glue.py) does not reach and that enlarge the rational span from 3,769 to 3,781 (the
total is the residue-theorem bound of boundary.py). f(i) - i = 1144153155 for A, 1245151515 for B, and their rotations.

A (rational): columns 012, 45, 78 parallel; 6, 7, 9 collinear. B (two solutions, only the sum is rational): columns 01, 45, 67, 89 parallel; 0, 2, 3 collinear.
With C = X D, the plane A = X^perp in F^6 is found from the incidences. The sum over the two solutions t = c +- sqrt(d) of s (m . b)^4, m = the minors
of X, is written as five fourth powers with coefficients in F_p, so that B enters the products like five ordinary terms."""
import itertools, numpy as np
from cells import residue, dual
from vec import V, U, det0
CELL_A=(1,2,6,7,5,10,9,8,13,14); CELL_B=(1,3,6,8,5,10,7,12,9,14)
class V2:
    """F_p[w]/(w^2 - d), with d (N) depending on the point: numbers are arrays (..., N, 2)."""
    def __init__(s,v,d): s.v=v; s.p=v.p; s.d=d
    def up(s,a): return np.stack([a,np.zeros_like(a)],-1)
    def mul(s,a,b):
        p=s.p; x=(a[...,0]*b[...,0]%p+a[...,1]*b[...,1]%p*s.d%p)%p; y=(a[...,0]*b[...,1]%p+a[...,1]*b[...,0]%p)%p; return np.stack([x,y],-1)
    def sub(s,a,b): return (a+s.p-b)%s.p
    def add(s,a,b): return (a+b)%s.p
    def inv(s,a):
        n=s.v.sub(a[...,0]*a[...,0]%s.p,a[...,1]*a[...,1]%s.p*s.d%s.p); i=s.v.inv(n); return np.stack([a[...,0]*i%s.p,s.v.neg(a[...,1]*i%s.p)],-1)
    def matmul(s,A,B):
        t=np.zeros((A.shape[0],B.shape[1])+A.shape[2:],U)
        for m in range(A.shape[1]): t=s.add(t,s.mul(A[:,m,None],B[None,m]))
        return t
    def rref(s,A):
        A=A.copy(); piv=[]; r=0
        for c in range(A.shape[1]):
            q=[i for i in range(r,len(A)) if A[i,c].any()]
            if not q: continue
            q0=next((i for i in q if A[i,c].any(-1).all()),None)
            if q0 is None: raise ZeroDivisionError("special point")
            if q0!=r: A[[r,q0]]=A[[q0,r]]
            A[r]=s.mul(A[r],s.inv(A[r,c])[None])
            for i in range(len(A)):
                if i!=r and A[i,c].any(): A[i]=s.sub(A[i],s.mul(A[r],A[i,c][None]))
            piv.append(c); r+=1
            if r==len(A): break
        return A[:r],piv
    def rank(s,A): return 0 if 0 in A.shape[:2] else len(s.rref(A)[1])
    def null(s,A):
        R,piv=s.rref(A); c=A.shape[1]; free=[j for j in range(c) if j not in piv]; out=np.zeros((len(free),c)+A.shape[2:],U)
        for a,f in enumerate(free):
            out[a,f,:,0]=1
            for i,q in enumerate(piv): out[a,q]=s.sub(np.zeros_like(R[i,f]),R[i,f])
        return out
    def det(s,A):
        A=A.copy(); n=len(A); d=s.up(np.ones(A.shape[2],U))
        for c in range(n):
            q=next((i for i in range(c,n) if A[i,c].any(-1).all()),None)
            if q is None:
                if A[c:,c].any(): raise ZeroDivisionError("special point")
                return np.zeros_like(d)
            if q!=c: A[[c,q]]=A[[q,c]]; d=s.sub(np.zeros_like(d),d)
            d=s.mul(d,A[c,c]); iv=s.inv(A[c,c])
            for i in range(c+1,n):
                if A[i,c].any(): A[i,c:]=s.sub(A[i,c:],s.mul(A[c,c:],s.mul(A[i,c],iv)[None]))
        return d
def residue2(w,f,C,z):
    """cells.residue over the quadratic extension: (s, C(alpha))."""
    from cells import bridges
    n=len(f); k=len(C); br,col=bridges(f); D=C.copy(); al=[]; N=C.shape[2]
    for a,b,fa in br:
        cols=[c for c in dict.fromkeys([b]+[c%n for c in range(b+1,fa+1)]) if c!=a]; keep=[]
        for c in cols[1:]:
            if w.rank(D[:,keep+[c]])>len(keep): keep.append(c)
        R,piv=w.rref(np.concatenate([D[:,[b]],D[:,keep],D[:,[a]]],1)); assert piv==list(range(len(keep)+1)),"bridge"
        al.append(w.inv(R[0,-1])); D[:,b]=w.sub(D[:,b],w.mul(D[:,a],al[-1][None]))
    C0=np.zeros_like(C); dC=np.zeros((len(br),)+C.shape,U)
    for i,c in enumerate(col): C0[i,c,:,0]=1
    for t in range(len(br)-1,-1,-1):
        a,b,_=br[t]; dC[:,:,b]=w.add(dC[:,:,b],w.mul(dC[:,:,a],al[t][None,None])); dC[t,:,b]=w.add(dC[t,:,b],C0[:,a]); C0[:,b]=w.add(C0[:,b],w.mul(C0[:,a],al[t][None]))
    z2=w.up(z); assert not w.matmul(C0,z2).any(),"C z != 0"
    s=w.det(np.concatenate([w.matmul(dC[t],z2).reshape(1,4*k,N,2) for t in range(len(br))]))
    for x in al: s=w.mul(s,x)
    return w.inv(s),C0
def col(D,*i): return D[:,list(i)].transpose(1,0,2)                                                 # columns as row vectors
def cell_A(v,z):
    """(s, C). The row of C on 3, 6, 7, 8, 9 fixes v1 in <D7, D8>; v1 = pi0 + w with pi0 in <D0 D1 D2>, w in <D4 D5>; the plane pi in <D0 D1 D2> has
    pi = lambda w mod Q = <D6 D7 D8 D9>. A = <pi, w>."""
    D=dual(v,z); x=v.null(np.concatenate([col(D,0,1,2),col(D,4,5)])); assert len(x)==1; c=v.matmul(x,D)[0]; v1=(D[:,7]*c[8]+v.neg(D[:,8]*c[7]%v.p))%v.p
    q=v.null(np.concatenate([col(D,0,1,2),col(D,4,5),v1[None]]).transpose(1,0,2)); assert len(q)==1
    w=(D[:,4]*q[0,3]+D[:,5]*q[0,4])%v.p; L=v.null(np.concatenate([col(D,0,1,2),w[None],col(D,6,7,8,9)]).transpose(1,0,2)); assert len(L)==2
    A=np.concatenate([v.matmul(L[:,:3],col(D,0,1,2)),w[None]]); C=v.matmul(v.null(A),D); return residue(v,CELL_A,C,z)
def cell_B(v,z):
    """(field, s, C) over F_p[w]: A is spanned by w_i(t) on the lines 45, 67, 89 with the same image modulo Q = <D0 D1 D2 D3>, i.e. w_i linear in t, and
    <w_1 - w_2, w_2 - w_3> meets <D0 D1> inside Q: a quadratic equation for t."""
    p=v.p; D=dual(v,z); N=z.shape[2]; K=v.null(col(D,0,1,2,3)); im=lambda i: v.matmul(K,D[:,[i]])[:,0]                      # (2,N): the image modulo Q
    def lift(i,j,e):                                                                                       # the combination of D_i, D_j with image e
        a,b=im(i),im(j); d=v.inv(v.sub(a[0]*b[1]%p,a[1]*b[0]%p)); x=v.sub(e[0]*b[1]%p,e[1]*b[0]%p)*d%p; y=v.sub(a[0]*e[1]%p,a[1]*e[0]%p)*d%p; return (D[:,i]*x+D[:,j]*y)%p
    o,l=np.zeros(N,U),np.ones(N,U); W=[[lift(i,j,np.stack(e)) for e in ((l,o),(o,l))] for i,j in ((4,5),(6,7),(8,9))]       # w_i = W0 + t W1
    B=v.null(np.concatenate([K])); g=lambda x: v.rref(np.concatenate([B.transpose(1,0,2),x[:,None]],1))[0][:4,4]               # coordinates in Q
    d1=[g(v.sub(W[0][i],W[1][i])) for i in (0,1)]; d2=[g(v.sub(W[1][i],W[2][i])) for i in (0,1)]; q0,q1=g(D[:,0]),g(D[:,1]); e=lambda x,y: det0(np.stack([x,y,q0,q1]),v.pi)
    c0=e(d1[0],d2[0]); c1=v.add(e(d1[0],d2[1]),e(d1[1],d2[0])); c2=e(d1[1],d2[1]); i2=v.inv(c2*U(2)%p); disc=v.sub(c1*c1%p,c0*c2%p*U(4)%p)
    w=V2(v,disc); t=np.stack([v.neg(c1)*i2%p,i2],-1)                                                          # t = (-c1 + w)/(2 c2), w^2 = disc
    A=np.stack([w.add(w.up(a),w.mul(w.up(b),t[None])) for a,b in W]); X=w.null(A); C=w.matmul(X,w.up(D)); s,C0=residue2(w,CELL_B,C,z); return w,s,C0
def minors2(w,X):
    """The 20 minors of X (3,6,N,2)."""
    X=X.transpose(1,0,2,3); r=[]
    for S in itertools.combinations(range(6),3):
        a,b,c=X[S[0]],X[S[1]],X[S[2]]; m=lambda i,j: w.sub(w.mul(b[i],c[j]),w.mul(b[j],c[i])); r.append(w.add(w.sub(w.mul(a[0],m(1,2)),w.mul(a[1],m(0,2))),w.mul(a[2],m(0,1))))
    return np.stack(r)
def _vandermonde(p):
    """h[l][j]: sum_l h[l][j] (a + l b)^4 = a^(4-j) b^j, l = 0..4."""
    from math import comb
    M=[[comb(4,j)*pow(l,j,p)%p for l in range(5)]+[int(i==j) for i in range(5)] for j in range(5)]
    for c in range(5):
        q=next(i for i in range(c,5) if M[i][c]); M[c],M[q]=M[q],M[c]; iv=pow(M[c][c],-1,p); M[c]=[x*iv%p for x in M[c]]
        for i in range(5):
            if i!=c: M[i]=[(x-M[i][c]*y)%p for x,y in zip(M[i],M[c])]
    return [[M[l][5+j] for j in range(5)] for l in range(5)]
def trace_terms(w,s,m):
    """Five (weight, minors) over F_p with sum weight (minors . b)^4 = Tr[s (m . b)^4], m = m0 + m1 w: Tr[s w^j] times the binomials."""
    from math import comb
    p=w.p; pi=w.v.pi; H=_vandermonde(pi); s0,s1=s[...,0],s[...,1]; d=w.d; T=[]; q=np.ones_like(d)
    for j in range(5):                                                                                      # Tr[s w^j] = 2 s0 d^(j/2) or 2 s1 d^((j+1)/2)
        T.append((s0 if j%2==0 else s1)*w.v.pw(d,(j+1)//2)%p*U(2)%p*U(comb(4,j))%p)
    out=[]
    for l in range(5):
        g=np.zeros_like(d)
        for j in range(5): g=(g+T[j]*U(H[l][j]))%p
        out.append((g,(m[...,0]+m[...,1]*U(l))%p))
    return out
