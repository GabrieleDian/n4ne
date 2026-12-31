"""Products of invariants by Laplace expansion: det(X_i|X_j) = sum_S +- minor_S(X_i) minor_{S^c}(X_j)."""
import itertools, numpy as np
from vec import det0, U
def minors(p,X,s):
    """X (inv,k,r,N), s (inv,N) -> (minors (inv,C(r,k),N), s, k)."""
    k,r=X.shape[1:3]; Y=X.transpose(1,2,0,3)
    return np.stack([det0(Y[:,list(S)],p) for S in itertools.combinations(range(r),k)],1),s,k
def pair(p,A,B,r):
    """s_i s_j det(X_i|X_j)^4 for all pairs: (inv_A,inv_B,N)."""
    P=U(p); a,sa,k=A; b,sb,_=B; idx={S:i for i,S in enumerate(itertools.combinations(range(r),r-k))}; t=np.zeros((a.shape[0],b.shape[0],a.shape[2]),U)
    for i,S in enumerate(itertools.combinations(range(r),k)):
        w=a[:,i][:,None]*b[:,idx[tuple(c for c in range(r) if c not in S)]][None]%P
        t+=(P-w) if (sum(S)-k*(k-1)//2)%2 else w                                    # at most C(r,k) <= 10 terms below 2^31
    t%=P; t=t*t%P; t=t*t%P
    return t*(sa[:,None]*sb[None]%P)%P
