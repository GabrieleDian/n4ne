import ctypes, numpy as np
from n4ne.native import library
L=library().n4ne_gradient
ld=np.longdouble
def fg(Z,y,k1):
    """Omega=A_{k1}*A_{K-k1} at Y=(1|y), and dOmega/dy. Z: n x (K+4), y: K x 4."""
    n,m=Z.shape; K=m-4; w=Z[:,:K]; zh=Z[:,K:]-w@y
    a=np.ascontiguousarray(np.hstack([zh,w]).astype(ld)); g=np.zeros_like(a); v=np.zeros(1,ld); mg=np.zeros(1,ld)
    L(n,K,k1,a.ctypes.data_as(ctypes.c_void_p),v.ctypes.data_as(ctypes.c_void_p),g.ctypes.data_as(ctypes.c_void_p),mg.ctypes.data_as(ctypes.c_void_p))
    return v[0],-(w.T@g[:,:4]),mg[0]
fg0=fg
def fg(Z,y,k1):
    """as fg0, with the cyclic rotation of the labels that has the smallest cancellations: the spurious poles depend on it, Omega does not"""
    best=fg0(Z,y,k1)
    if best[2]<30*abs(best[0]): return best
    for s in range(1,len(Z)):
        q=fg0(np.roll(Z,-s,axis=0),y,k1)
        if np.isfinite(q[0]) and not (np.isfinite(best[0]) and best[2]/abs(best[0])<=q[2]/abs(q[0])): best=q
        if best[2]<30*abs(best[0]): break
    return best
