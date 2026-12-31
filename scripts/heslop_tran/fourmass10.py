"""The invariants of the four-mass boxes at n = 10, for k = 2, 3, 4.

At each solution y of the four-mass cut the box (b0, b1, b2, b3) has the k = 2 function of the eight twistors on its four lines x_b = (b-1, b),
times one invariant for each corner. The corner between b and b' has the twistors A, z_b, ..., z_(b'-1), A' with A = y cap x_b, A' = y cap x_b'.
C_FM contains these points: a combination r of its rows gives A_b = C[r,b-1] z_(b-1) + C[r,b] z_b, the same for the bosonised components. The corners share k - 2.
usage: check p procs   (cells, residues, number of independent odd elements, the even sums against the rational invariants for k = 3)"""
from glue import *
from cells import solve as solve_cell, FOURMASS8
from oneloop9 import disc
n=10; REPS=((0,2,4,6),(0,2,4,7),(0,2,5,7))
def elements(v,z,b,k):
    """sqrt(Delta) (N) and [(label, [(s, C) for the two solutions])], C (k,10,N) with C z = 0."""
    N=z.shape[2]; ix=[q for a in b for q in ((a-1)%n,a)]; z8=z[ix]; f=FOURMASS8[0]; Cs=solve_cell(v,f,dual(v,z8)); root=solve_cell.root*v.pw(det0(z8[:4],v.pi),2)%v.p; e=np.zeros((n,n,N),U); out={}
    for i in range(n): e[i,i]=1
    for C in Cs:
        s,C8=residue(v,f,C,z8); F=np.zeros((2,n,N),U); F[:,ix]=C8; R=(F[0]+F[1]*U(7))%v.p      # one row can vanish on a line
        A=[(np.stack([e[(a-1)%n]*R[(a-1)%n]%v.p,e[a]*R[a]%v.p]).sum(0)%v.p) for a in b]; co=[]      # A_b as a combination of the ten twistors
        for i in range(4):
            a,c=b[i],b[(i+1)%4]; T=np.stack([A[i]]+[e[(a+q)%n] for q in range((c-a)%n)]+[A[(i+1)%4]]); co.append((T,v.matmul(T,z)))
        ext=[v.matmul(T,z)[0] for T,_ in co]; assert v.rank(np.stack(ext))==2,"the four points are not on a line"
        for ks in itertools.product(range(k-1),repeat=4):
            if sum(ks)!=k-2: continue
            for x in itertools.product(*[[(g,sa,v.matmul(X,T)) for g,sa,X in subinvariants(v,w,q)] for q,(T,w) in zip(ks,co)]):
                t=s
                for _,sa,_ in x: t=t*sa%v.p
                out.setdefault((ks,tuple(g for g,_,_ in x)),[]).append((t,np.concatenate([F]+[X for _,_,X in x])))
    return root,[(l,x) for l,x in out.items()]
def discriminants(v,z):
    X_=lambda i,j: det0(np.stack([z[(i-1)%n],z[i],z[(j-1)%n],z[j]]),v.pi); return [disc(X_,v.pi,b) for b in REPS]
def square_points(v,N,rng):
    """Points where the discriminants of the three representative boxes are squares."""
    got=[]; c=0
    while c<N:
        z=rng.integers(1,v.pi,size=(n,4,10*N+40)).astype(U); ok=np.ones(z.shape[2],bool)
        for d in discriminants(v,z): ok&=v.pw(d,(v.pi-1)//2)==1
        got.append(z[...,ok]); c+=int(ok.sum())
    return np.concatenate(got,2)[...,:N]
if __name__=="__main__" and sys.argv[1]=="check":
    p=int(sys.argv[2]); v=V(p); N=30; rng=np.random.default_rng(3); z=square_points(v,N,rng); ds=discriminants(v,z); init(); import modrank as gr
    for b,d in zip(REPS,ds):
        for k in (2,3,4):
            root,E=elements(v,z,b,k); assert np.array_equal(root*root%v.p,d),"discriminant"; W=rng.integers(1,p,size=(6,k,N)).astype(U); odd=[]; info=[]
            for l,two in E:
                q=[]
                for s,C in two:
                    assert not v.matmul(C,z).any(); f=perm_of_matrix([[int(x) for x in y] for y in C[:,:,0]],n,p); assert (cell_dim(f),k_of(f))==(4*k,k),"cell"
                    s1,C1=residue(v,f,C,z); pv=v.rref(C)[1]; r=s*v.pw(v.det(C[:,pv]),4)%v.p*v.inv(s1*v.pw(v.det(C1[:,pv]),4)%v.p)%v.p; assert len(set(map(int,r)))==1; q.append((f,int(r[0]) if r[0]==1 else int(r[0])-p))
                y=[s*v.pw(v.det(v.matmul(C[:,4:],W)),4)%v.p for s,C in two]; odd.append(v.sub(y[0],y[1])*root%v.p); assert q[0][0]==q[1][0]; info.append((l[0],l[1],"".join(map(str,(x-i for i,x in enumerate(q[0][0])))),q[0][1],q[1][1]))
            print(b,"k =",k,": elements",len(E),", independent odd ones",gr.rank(np.array(odd),p)); [print("   ",*x) for x in info]
