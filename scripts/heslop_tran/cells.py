"""All Yangian invariants of N^kMHV on 4k-dimensional positroid cells: the localised C, and the residue s from the bridge
coordinates (Arkani-Hamed et al.), for k = 1, k = n-5 and (n,k) = (8,2) (including the pair of four-mass-box solutions)."""
import sys, itertools, os
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","src"))
import numpy as np
from n4ne.positroid import k_of, cell_dim, interval_rank
from vec import V,U

def cells(n,k,d):
    out=[]
    for w in itertools.permutations(range(n)):
        fx=[a for a in range(n) if w[a]==a]
        base=[w[a] if w[a]>a else w[a]+n for a in range(n)]
        s0=sum(base[a]-a for a in range(n))//n
        if not (s0-len(fx)<=k<=s0): continue
        for low in itertools.combinations(fx,s0-k):
            f=list(base)
            for a in low: f[a]=a
            if cell_dim(tuple(f))==d: out.append(tuple(f))
    return out

def bridges(f):
    """[(a,b)] removed in order until every column is fixed; and the coloops at the end."""
    n=len(f); f=list(f); out=[]
    fixed=lambda c: f[c]==c or f[c]==c+n
    while not all(fixed(c) for c in range(n)):
        done=False
        for a in range(n):
            if fixed(a): continue
            for b in range(a+1,n):
                if fixed(b): continue
                if f[a]<f[b]:
                    out.append((a,b,f[a])); f[a],f[b]=f[b],f[a]; done=True
                break
            if done: break
        if not done: raise RuntimeError("no bridge")
    return out,[c for c in range(n) if f[c]==c+n]

def residue(v,f,C,z):
    """(s, C(alpha)): canonical-form residue of cell f at the point C (k,n,N), z (n,4,N)."""
    n=len(f); k=C.shape[0]; N=C.shape[2]; br,col=bridges(f); D=C.copy(); al=[]
    for a,b,fa in br:
        cols=[b]+[c%n for c in range(b+1,fa+1) if c%n!=a or c<n]
        cols=[c for c in dict.fromkeys(cols) if c!=a]
        # c_a = x c_b + span(b+1..fa); keep an independent subset of the span
        M=D[:,cols[1:]] if len(cols)>1 else np.zeros((k,0,N),U)
        keep=[]
        for j in range(M.shape[1]):
            if v.rank(M[:,keep+[j]])>len(keep): keep.append(j)
        A=np.concatenate([D[:,[b]],M[:,keep],D[:,[a]]],1)
        R,piv=v.rref(A)
        if piv!=list(range(len(keep)+1)): raise RuntimeError(f"cell {f}: bridge {(a,b,fa)} does not apply")
        al.append(v.inv(R[0,-1])); D[:,b]=v.sub(D[:,b],D[:,a]*al[-1]%v.p)
    # forward with derivatives
    C0=np.zeros((k,n,N),U); dC=np.zeros((len(br),k,n,N),U)
    for i,c in enumerate(col): C0[i,c]=1
    for t in range(len(br)-1,-1,-1):
        a,b,_=br[t]
        dC[:,:,b]=v.add(dC[:,:,b],dC[:,:,a]*al[t]%v.p); dC[t,:,b]=v.add(dC[t,:,b],C0[:,a])
        C0[:,b]=v.add(C0[:,b],C0[:,a]*al[t]%v.p)
    if v.matmul(C0,z).any(): raise RuntimeError("C z != 0")
    J=np.concatenate([v.matmul(dC[t],z).reshape(1,4*k,N) for t in range(len(br))])
    s=v.det(J)
    for x in al: s=s*x%v.p
    return v.inv(s),C0

def dual(v,z):
    """D (n-4,n,N) with D z = 0 and the identity in the last n-4 columns."""
    n=z.shape[0]; N=z.shape[2]
    A=np.concatenate([z[:4].transpose(1,0,2),z[4:].transpose(1,0,2)],1); R,_=v.rref(A)
    D=np.zeros((n-4,n,N),U)
    for i in range(n-4):
        D[i,4+i]=1; D[i,:4]=v.neg(R[:,4+i])
    return D

def meet(v,spaces):
    """Rows spanning the intersection of row spans (r_i,m,N)."""
    E=np.concatenate([v.null(S) for S in spaces]); return v.null(E)

def from_A(v,A,D):
    """C = {c = x D : x annihilates A}: x in null(A)."""
    return v.matmul(v.null(A),D)

def conditions(f):
    """Loops, and the cyclic intervals I (loops removed) with nullity: list of (I, rank)."""
    n=len(f); loops=[a for a in range(n) if f[a]==a]; out=[]
    rest=[a for a in range(n) if f[a]!=a]
    for i in range(n):
        for L in range(2,n):
            I=[(i+x)%n for x in range(L)]
            if I[0] in loops or I[-1] in loops: continue
            J=[a for a in I if a not in loops]; out.append((tuple(J),interval_rank(f,i,L)))
    return loops,out

def solve(v,f,D,mask=False):
    """List of C solving C z = 0 in the closure of cell f (0, 1 or 2 solutions)."""
    n=len(f); k=k_of(f); m=n-4; q=m-k                    # A is a q-plane in F^m, columns of C = D_i mod A
    loops,cond=conditions(f); col=lambda I: D[:,list(I)].transpose(1,0,2)
    if q==0: return [D]
    if len(loops)>q: return []
    inside=[];                                          # spaces containing A
    lines=[]                                             # spaces meeting A in >= t dims
    for I,r in cond:
        g=min(len(I),m); t=g-r                           # dim(A cap span D_I) must be >= t
        if t<=0: continue
        if t>q: return []
        if g==m and t==q: continue                       # trivial: the columns I span everything
        (inside if t==q else lines).append(tuple(sorted(I)) if t==q else (tuple(sorted(I)),t))
    L=col(loops) if loops else np.zeros((0,m,D.shape[2]),U)
    if inside:
        S=meet(v,[col(I) for I in set(inside)])
        if S.shape[0]<q: return []
    else: S=None
    if loops:
        if S is not None and v.rank(np.concatenate([S,L]))>S.shape[0]: return []
        if len(loops)==q: return [from_A(v,L,D)]
    if S is not None and S.shape[0]==q: return [from_A(v,S,D)]
    if (n,k)!=(8,2): return None
    # q = 2, m = 4
    prs=[I for I,t in lines if len(I)==2]
    if len(loops)==1:                                    # A = D_i + point: meets two lines
        if len(prs)!=2: return None
        pl=[np.concatenate([L,col(I)]) for I in prs]
        return [from_A(v,meet(v,pl),D)]
    if S is not None:                                    # plane S (3-dim) and two lines meeting it
        if S.shape[0]!=3 : return None
        # drop pairs inside the plane's index set
        trip=[I for I in set(inside)]; pr=[I for I in prs if not any(set(I)<=set(T) for T in trip)]
        if len(pr)!=2: return None
        return [from_A(v,np.concatenate([meet(v,[S,col(I)]) for I in pr]),D)]
    if len(prs)!=4: return None
    # four-mass box: A meets the four lines; P = u + t w on line 1, Q = plane(P, line 2) cap line 3
    l1,l2,l3,l4=[col(I) for I in prs]
    br=lambda a,b,c,d: v.det(np.stack([a,b,c,d]))
    def Q(P): return v.sub(l3[0]*br(P,l2[0],l2[1],l3[1])%v.p, l3[1]*br(P,l2[0],l2[1],l3[0])%v.p)
    q0,q1=Q(l1[0]),Q(l1[1])
    F=lambda P,q: br(P,q,l4[0],l4[1])
    c0=F(l1[0],q0); c1=v.add(F(l1[0],q1),F(l1[1],q0)); c2=F(l1[1],q1)
    disc=v.sub(c1*c1%v.p,c0*c2%v.p*U(4)%v.p); r,ok=v.sqrt(disc)
    if mask: return ok
    if not ok.all(): raise ZeroDivisionError("four-mass box: the discriminant is not a square")
    solve.root=r                                          # the branch: solutions are returned in the order (+r, -r)
    i2=v.inv(c2*U(2)%v.p); out=[]
    for sg in (r,v.neg(r)):
        t=v.sub(sg,c1)*i2%v.p
        out.append(from_A(v,np.stack([v.add(l1[0],l1[1]*t%v.p),v.add(q0,q1*t%v.p)]),D))
    return out

FOURMASS8=[(1,4,3,6,5,8,7,10),(3,2,5,4,7,6,9,8)]

def points(v,n,N,rng):
    """n x 4 x N random twistors; at n = 8 only those where both four-mass boxes are rational mod p."""
    if n!=8: return rng.integers(1,v.pi,size=(n,4,N)).astype(U)
    got=[]; c=0
    while c<N:
        z=rng.integers(1,v.pi,size=(n,4,4*N+40)).astype(U); D=dual(v,z)
        ok=solve(v,FOURMASS8[0],D,True)&solve(v,FOURMASS8[1],D,True); got.append(z[...,ok]); c+=int(ok.sum())
    return np.concatenate(got,2)[...,:N]

def invariants(v,z,k,fs):
    """[(f,[(s,X)])] with X (k,n-4,N): C = X D (one entry, or the two solutions of a four-mass box)."""
    D=dual(v,z); out=[]
    for f in fs:
        sol=solve(v,f,D)
        if sol is None: raise RuntimeError(f"cell {f} not handled {conditions(f)}")
        if not sol: continue
        tt=[]
        for C in sol:
            s,C0=residue(v,f,C,z); tt.append((s,C0[:,4:]))
        out.append((f,tt))
    return out,D
if __name__=="__main__":
    import time, modrank as gr
    n=int(sys.argv[1]); N=int(sys.argv[2]); v=V(int(sys.argv[3])); rng=np.random.default_rng(1); z=points(v,n,N,rng)
    for k in range(1,n-4):
        t=time.time(); fs=cells(n,k,4*k); I,D=invariants(v,z,k,fs)
        W=rng.integers(1,v.pi,size=(n-4,k,N)).astype(U)
        val=[[s*v.pw(v.det(v.matmul(X,W)),4)%v.p for s,X in tt] for f,tt in I]
        A=np.array([sum(x)%v.p for x in val],U); one=np.array([x[0] for x in val if len(x)==1],U)
        print(n,k,"cells",len(fs),"with support",len(I),"pairs",sum(len(x)==2 for x in val),"rank",gr.rank(A,v.pi),"without pairs",gr.rank(one,v.pi),"points",N,f"{time.time()-t:.0f}s",flush=True)
