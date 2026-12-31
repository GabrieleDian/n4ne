"""Upper bound on the number of independent k-invariants: the residue theorem on every cell of dimension 4k+1 says that the signed sum of
its boundary cells of dimension 4k (those with kinematic support; both solutions summed if there are two) vanishes. The rank mod 2 of these
relations is at most the rank over Q, so (supported cells) - (rank mod 2) bounds the dimension of the rational span. usage: n k procs cells.pkl"""
import sys, time, pickle, itertools
from multiprocessing import Pool
from cells import *
def boundary(f):
    """The codimension-one cells: exchange f(a), f(b) for a < b < a + n with f(a) < f(b), dimension down by one."""
    n=len(f); d=cell_dim(f); out=set()
    for a in range(n):
        for b in range(a+1,a+n):
            fb=f[b%n]+(b//n)*n
            if not (b<=f[a]<fb<=a+n): continue
            g=list(f); g[a]=fb; g[b%n]=f[a]-(b//n)*n; g=tuple(g)
            if all(i<=g[i]<=i+n for i in range(n)) and cell_dim(g)==d-1: out.add(g)
    return out
def part(a):
    n,k,w0=a; out=set()
    for u in itertools.permutations([x for x in range(n) if x!=w0]):
        w=(w0,)+u; base=[w[a] if w[a]>a else w[a]+n for a in range(n)]; s0=sum(base[a]-a for a in range(n))//n; fx=[a for a in range(n) if w[a]==a]
        if not s0-len(fx)<=k<=s0: continue
        for low in itertools.combinations(fx,s0-k):
            f=list(base)
            for q in low: f[q]=q
            f=tuple(f)
            if cell_dim(f)==4*k+1:
                r=frozenset(g for g in boundary(f) if g in S)
                if r: out.add(r)
    return out
def rank2(rows):
    piv={}
    for x in rows:
        while x:
            h=x.bit_length()
            if h not in piv: piv[h]=x; break
            x^=piv[h]
    return len(piv)
if __name__=="__main__":
    n,k,procs=map(int,sys.argv[1:4]); S=set(pickle.load(open(sys.argv[4],"rb"))); t0=time.time(); ix={f:i for i,f in enumerate(sorted(S))}
    with Pool(procs) as po: R=set().union(*po.map(part,[(n,k,i) for i in range(n)],chunksize=1))
    r=rank2(sorted(sum(1<<ix[g] for g in q) for q in R)); print(f"n={n} k={k}: supported cells {len(S)}, distinct relations {len(R)}, rank mod 2 {r}, upper bound {len(S)-r}",f"{time.time()-t0:.0f}s")
