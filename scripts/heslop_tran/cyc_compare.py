"""The amplitudes recovered by cyc.py (factors of the rank-one matrices) against the BCFW trees, at fresh generic bosonised points:
the ratio must not depend on the point, and the two ratios of a conjugate pair must multiply to one. usage: n p"""
import sys, pickle
from multiprocessing import Pool
from cyc import *
from n4ne.field import GF
from n4ne.bcfw import originals, amplitude
def one(a):
    n,p,k,vec,reps_=a; v=V(p); N=6; rng=np.random.default_rng(777); z=rng.integers(1,p,size=(n,4,N)).astype(U); W=rng.integers(1,p,size=(n-4,k,N)).astype(U)
    rec=v.matmul(np.array(vec,U)[None,:,None]*np.ones((1,1,N),U),value(v,orbit_sum(v,z,k,reps_,kind(n,k)),W)[:,None])[0,0]; F=GF(p); out=[]
    for q in range(N):
        t=0
        for s,C in amplitude(originals([[F(int(z[i,m,q])) for m in range(4)] for i in range(n)],F),k,F):
            X=np.array([[x.v for x in r[4:]] for r in C],U)[:,:,None]; t=(t+s.v*int(v.pw(v.det(v.matmul(X,W[...,[q]])),4)[0]))%p
        out.append(int(rec[q])*pow(t,-1,p)%p)
    return k,out
if __name__=="__main__":
    n=int(sys.argv[1]); p=int(sys.argv[2]); d=np.load(f"cyc{n}_{p}.npz"); B=pickle.load(open(f"cycB{n}_{p}.pkl","rb")); A=d["A"].astype(U); r=n-4; nc=A.shape[1]
    E,pv=gr.ech(np.concatenate([A,d["y"][:,None]],1),p); assert pv==list(range(nc)); x=E[:,-1]; o=0; J=[]
    for k in range(1,r//2+1):
        a,b=len(B[k]),len(B[r-k])
        if 2*k==r: M=np.zeros((a,a),U); i,j=np.triu_indices(a); M[i,j]=x[o:o+len(i)]; M[j,i]=x[o:o+len(i)]; o+=len(i)
        else: M=x[o:o+a*b].reshape(a,b); o+=a*b
        i,j=[int(t[0]) for t in np.nonzero(M)]; u=M[:,j]; w=M[i]*U(pow(int(M[i,j]),-1,p))%U(p); J.append((n,p,k,u.tolist(),B[k]))
        if 2*k!=r: J.append((n,p,r-k,w.tolist(),B[r-k]))
    with Pool(4) as po: res=dict(po.map(one,J,chunksize=1))
    for k in sorted(res): print(f"n={n} p={p} A_{k}: recovered/BCFW at 6 points",[rational(q,p) for q in res[k]],"constant:",len(set(res[k]))==1)
    for k in range(1,r//2+1): print(f"  product of the ratios for ({k},{r-k}):",rational(res[k][0]*res[r-k][0]%p,p) if 2*k!=r else ("ratio^2/matrix entry consistent with b b^T",rational(res[k][0],p)))
