"""The relations found by tree10rot.py at n = 10 and what they mean for uniqueness. usage: p (in the run directory: null_even, null_odd, trees10, basis10rot)
Every null vector lies in A_3 x A_3. If all are u w^T + w u^T with one common u, i.e. u.w = 0 as a product of invariants, the general solution is
a a^T + u w^T + w u^T, w in a space W. It has rank one with w != 0 only if a lies in span(u, w), when the other solution is a reflection of a. So if a is not in
u + W, rank one restores uniqueness."""
import os, sys, pickle, numpy as np, modrank as gr
from tree10 import rational
from vec import U
p=int(sys.argv[1]); P=U(p); L=pickle.load(open(f"basis10rot_{p}.pkl","rb")); C,E,O=L[3]; e,o=len(E),len(O); D=e+o
def split(f):
    """The A_3 x A_3 part on E3 + O3 as symmetric matrices; every other block must vanish."""
    d=pickle.load(open(f,"rb")); out=[]
    for x in d["X"]:
        M=np.zeros((D,D),U); q=0
        for name,a,b in d["blocks"]:
            m=a*b if b else a*(a+1)//2; y=x[q:q+m]; q+=m
            if name=="E3 E3": i,j=np.triu_indices(a); M[i,j]=y; M[j,i]=y
            elif name=="O3 O3": i,j=np.triu_indices(a); M[e+i,e+j]=y; M[e+j,e+i]=y
            elif name=="E3 O3": y=y.reshape(a,b); M[:e,e:]=y; M[e:,:e]=y.T
            else: assert not y.any(),name
        out.append(M)
    return out
rk=lambda A: gr.rank(np.array(A,U),p)
Ms=split(f"null_even_{p}.pkl"); ne=len(Ms); fo=f"null_odd_{p}.pkl"
if os.path.exists(fo): Ms+=split(fo)
else: print("no odd null vectors yet")
print("relations: even",ne,"odd",len(Ms)-ne,"; ranks",[rk(M) for M in Ms])
rows=[gr.ech(M,p)[0] for M in Ms]                                                 # row spaces; the common u is their intersection
def meet(A,B):
    K=np.concatenate([A,(P-B)%P]); R,pv=gr.ech(np.concatenate([K,np.eye(len(K),dtype=U)],1),p); k=[r[A.shape[1]:] for r in R if not r[:A.shape[1]].any()]
    return np.array([sum(int(c)*A[i]%P for i,c in enumerate(q[:len(A)]))%P for q in k],U) if k else np.zeros((0,A.shape[1]),U)
u=rows[0]
for R in rows[1:]:
    u=meet(u,R)
    if not len(u): break
print("common directions of all the row spaces:",len(u))
def show(x):
    x=x*U(pow(int(x[np.nonzero(x)[0][0]]),-1,p))%P; return [(("E" if i<e else "O"),tuple(f-j for j,f in enumerate(C[(E+O)[i]])),"%d/%d"%rational(int(x[i]),p)) for i in np.nonzero(x)[0]]
if len(u)==1:
    u=u[0]; s=show(u); pickle.dump([(x[0],x[1],x[2]) for x in s],open("u10.pkl","wb")); print("u:",len(s),"terms",s[:6]); c=int(np.nonzero(u)[0][0]); W=[]
    for M in Ms:                                                                       # M = u w^T + w u^T, u[c] = 1: M[c] = w + w_c u, M[c,c] = 2 w_c
        u1=u*U(pow(int(u[c]),-1,p))%P; h=U(int(M[c,c])*pow(2,-1,p)%p); w=(M[c]+P-h*u1%P)%P
        assert np.array_equal((np.outer(u1,w)%P+np.outer(w,u1)%P)%P,M),"not of the form u w + w u"; W.append(w)
    print("all relations are u w^T + w u^T; dim W",rk(W),", dim(u, W)",rk([u]+W))
    t=pickle.load(open(f"trees10_{p}.pkl","rb")); d0={k:len(b) for k,b in t["basis"].items()}; m=d0[3]; assert [C[i] for i in E[:m]]==t["basis"][3]
    q=d0[1]*d0[5]+d0[2]*d0[4]; A=np.zeros((D,D),U); i,j=np.triu_indices(m); A[i,j]=t["x"][q:]; A[j,i]=t["x"][q:]; assert rk(A)==1; a=A[np.nonzero(A)[0][0]]
    n0=rk([u]+W); print("a in span(u, W):",rk([u]+W+[a])==n0,"; terms of a",int((a!=0).sum()),"; coefficient of a on the leading term of u",int(a[c]))
    for i,w in enumerate(gr.ech(np.array(W),p)[0]): s=show(w); print(f"w{i}: {len(s)} terms, even {sum(x[0]=='E' for x in s)}, odd {sum(x[0]=='O' for x in s)}, first",s[:4])
