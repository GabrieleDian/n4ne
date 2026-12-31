import sys
sys.path.insert(0,'.')
from readpc import read
def min_maxmult(g, cap=6):
    n=len(g); A=[set(a) for a in g]
    e0=[len(a)-4 for a in g]
    if sum(e0)%2: return None
    for K in range(1,cap+1):
        seen=set()
        def rec(e,mult):
            key=(tuple(e),tuple(sorted(mult.items())))
            if key in seen: return False
            seen.add(key)
            if not any(e): return True
            v=max(range(n),key=lambda i:e[i])
            for u in range(n):
                if u!=v and u not in A[v] and e[u]>0:
                    p=(min(u,v),max(u,v))
                    if mult.get(p,0)<K:
                        e[v]-=1;e[u]-=1;mult[p]=mult.get(p,0)+1
                        ok=rec(e,mult)
                        e[v]+=1;e[u]+=1;mult[p]-=1
                        if mult[p]==0: del mult[p]
                        if ok: return True
            return False
        if rec(list(e0),{}): return K
    return None
for fn in sys.argv[1:]:
    from collections import Counter
    c=Counter(min_maxmult(g) for g in read(fn))
    print(fn.split('/')[-1], dict(sorted(c.items(),key=lambda x:(x[0] is None, x[0] or 0))))
