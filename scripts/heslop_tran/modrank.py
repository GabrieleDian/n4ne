import numpy as np, ctypes, os
U=np.uint64
_d=os.path.dirname(os.path.abspath(__file__)); _so=os.path.join(_d,"rk.so")
if not os.path.exists(_so):
    import subprocess
    subprocess.check_call(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",os.path.join(_d,"rk.c"),"-o",_so])
_l=ctypes.CDLL(_so).rref; _l.restype=ctypes.c_int64
def ech(A,p,full=True):
    """Reduced row echelon form mod p < 2^31 and the pivot columns."""
    B=np.ascontiguousarray(A%U(p)).astype(np.uint32); piv=np.zeros(max(B.shape),np.int64)
    r=_l(B.ctypes.data_as(ctypes.c_void_p),ctypes.c_int64(B.shape[0]),ctypes.c_int64(B.shape[1]),ctypes.c_uint32(p),piv.ctypes.data_as(ctypes.c_void_p),int(full))
    return B[:r].astype(U),[int(x) for x in piv[:r]]
def rank(A,p): return len(ech(A,p,False)[1])
