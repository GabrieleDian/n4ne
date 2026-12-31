"""All cyclic k = 3 invariants w with u.w = 0, for the u of relations10.py (rational coefficients in u10.pkl): evaluate u.E_j and u.O_j at new random
points, at any prime. No elimination of the large system is needed. usage: p procs points (needs glue10_3.pkl, u10.pkl, basis10rot_2147483587.pkl)"""
import tree10, tree10rot, sys, pickle, numpy as np, modrank as gr
from multiprocessing import Pool
from tree10 import *
p,procs,N=map(int,sys.argv[1:4]); tree10.P0=p; tree10.LIB=tree10._lib(); T=table(); L=pickle.load(open("basis10rot_2147483587.pkl","rb"))[3]; P=U(p)
u=np.zeros(len(L[1]),U); ix={tuple(f-j for j,f in enumerate(L[0][i])):a for a,i in enumerate(L[1])}
for s,g,c in pickle.load(open("u10.pkl","rb")): a,b=map(int,c.split("/")); assert s=="E"; u[ix[g]]=a*pow(b,-1,p)%p
def part(seed):
    v=V(p); z=np.random.default_rng(seed).integers(1,p,size=(n,4,4)).astype(U); M,s,g=tree10rot.terms_of(v,z,3,L[0],T); g=np.array(g); m=2*len(L[0]); out=[]
    j,sg=complement(None,3)
    for q in range(4):
        b=M[:,j,q].copy()
        for c,x in enumerate(sg):
            if x: b[:,c]=v.neg(b[:,c])
        t=orbit_pairs(p,(M[:,:,q],s[:,q],g,m),(b,s[:,q],g,m),True); t=np.triu(t); t=t+np.triu(t,1).T; pp,pm,mp,mm=t[::2,::2],t[::2,1::2],t[1::2,::2],t[1::2,1::2]; ne=lambda x:P-x
        E=((pp+pm+mp+mm)%P)[np.ix_(L[1],L[1])]; O=((pp+ne(pm)+mp+ne(mm))%P)[np.ix_(L[1],L[2])]
        out.append(np.concatenate([(u[:,None]*E%P).sum(0)%P,(u[:,None]*O%P).sum(0)%P]))
    return out
if __name__=="__main__":
    with Pool(procs) as po: A=np.array([r for x in po.imap(part,range(90000,90000+-(-N//4))) for r in x],U)
    e=len(L[1])
    for name,B,ids in (("even",A[:,:e],L[1]),("odd",A[:,e:],L[2])):
        E,pv=gr.ech(B,p); free=[c for c in range(B.shape[1]) if c not in pv]; print(f"p={p} {name}: {len(B)} points, {B.shape[1]} w, rank {len(pv)}, kernel {len(free)}")
        for f in free: print("   w =",[(tuple(x-j for j,x in enumerate(L[0][ids[c]])),"%d/%d"%rational(int((P-E[i,f])%P),p)) for i,c in enumerate(pv) if E[i,f]]+[(tuple(x-j for j,x in enumerate(L[0][ids[f]])),"1/1")])
