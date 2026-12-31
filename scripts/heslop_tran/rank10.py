"""Rank of the rational k = 3 invariants at n = 10, without and with the traces of extra10.CELL_B. usage: p points procs (needs glue10_3.pkl)"""
import os
from glue import *
from pairs import minors
def chunk(a):
    p,seed,N,part=a; v=V(p); rng=np.random.default_rng(seed); z=rng.integers(1,p,size=(10,4,N)).astype(U); W=rng.integers(1,p,size=(6,3,N)).astype(U)
    if part is None:                                                 # the ten rotations of CELL_B, summed over the two solutions
        b=minors(p,W.transpose(1,0,2)[None],np.ones((1,N),U))[0][0]; o=[]
        for t in range(10): w,s,C=cell_B(v,np.roll(z,-t,0)); o.append(sum(g*v.pw((m*b%v.p).sum(0)%v.p,4)%v.p for g,m in trace_terms(w,s,minors2(w,np.roll(C,t,1)[:,4:])))%v.p)
        return seed,10**6,np.array(o,np.uint32)
    T=table(); fs=sorted(T)[part]
    return seed,part.start,np.array([s*v.pw(v.det(v.matmul(X,W)),4)%v.p for s,X in evaluate(v,z,T,fs)],np.uint32)
def check(p):
    """Every recipe against the residue of the cell at 2 points: same cell, same value up to sign."""
    v=V(p); z=np.random.default_rng(8).integers(1,p,size=(10,4,2)).astype(U); T=table(); fs=sorted(T)[::97]; D=dual(v,z); bad=0
    for f,(s,X) in zip(fs,evaluate(v,z,T,fs)):
        C=v.matmul(X,D); g=perm_of_matrix([[int(x) for x in r] for r in C[:,:,0]],10,p); s1,C1=residue(v,f,C,z); P=PIV(v,C); r=s*v.pw(v.det(C[:,P]),4)%v.p*v.inv(s1*v.pw(v.det(C1[:,P]),4)%v.p)%v.p
        bad+=g!=f or not (np.all(r==1) or np.all(r==p-1))
    return len(T),len(fs),bad
if __name__=="__main__":
    p,N,procs=map(int,sys.argv[1:4]); t0=time.time(); print("cells, checked, wrong:",check(p),f"{time.time()-t0:.0f}s",flush=True)
    if N:
        ch=200; M=len(table()); J=[(p,300+i,ch,slice(a,a+1100)) for i in range(-(-N//ch)) for a in range(0,M,1100)]+[(p,300+i,ch,None) for i in range(-(-N//ch))]
        with Pool(procs) as po: R=po.map(chunk,J,chunksize=1)
        A=np.concatenate([np.concatenate([x for s,a,x in R if s==300+i]) for i in range(-(-N//ch))],1); print("cells x points",A.shape,f"{time.time()-t0:.0f}s",flush=True)
        os.environ["OMP_NUM_THREADS"]=str(procs); E=gr.ech(A.T,p,False)[1]; print("rank without the last ten rows (traces):",sum(c<M for c in E),"; with them:",len(E),f"{time.time()-t0:.0f}s")
