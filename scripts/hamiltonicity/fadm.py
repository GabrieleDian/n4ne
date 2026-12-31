import sys
from functools import lru_cache
sys.path.insert(0,'.')
from readpc import read
def admissible(g):
    n=len(g); A=[set(a) for a in g]
    allowed=[[u for u in range(n) if u!=v and u not in A[v]] for v in range(n)]
    @lru_cache(maxsize=None)
    def rec(e):
        if not any(e): return True
        v=max(range(n),key=lambda i:e[i])
        if sum(e)%2 or e[v]>sum(e[u] for u in allowed[v]): return False
        for u in allowed[v]:
            if e[u]>0:
                l=list(e); l[v]-=1; l[u]-=1
                if rec(tuple(l)): return True
        return False
    e=tuple(len(a)-4 for a in g)
    return rec(e)
for fn in sys.argv[1:]:
    gs=read(fn); ad=[g for g in gs if admissible(g)]
    print(fn.split('/')[-1], "nonham:",len(gs),"numerator-admissible:",len(ad))
    for g in ad[:2]:
        print("   degs",sorted(len(a) for a in g)," ", "; ".join("%d:%s"%(v,",".join(map(str,a))) for v,a in enumerate(g)))
