import itertools, sys
# triangular bipyramid: equator 0,1,2 ; poles 3,4
faces=[(0,1,3),(1,2,3),(2,0,3),(0,1,4),(1,2,4),(2,0,4)]
E=set()
class GG:
  pass

for f in faces:
    for a,b in itertools.combinations(f,2): E.add(frozenset((a,b)))
nxt=5
for (a,b,c) in faces:
    x,y,z=nxt,nxt+1,nxt+2; nxt+=3
    E.update(frozenset(p) for p in [(x,y),(y,z),(z,x),(a,x),(b,x),(b,y),(c,y),(c,z),(a,z)])
n=nxt
from collections import Counter
deg=Counter(v for e in E for v in e)
print("n",n,"m",len(E),"mindeg",min(deg.values()))
adj=[0]*n
for e in E:
  u,v=tuple(e); adj[u]|=1<<v; adj[v]|=1<<u
full=(1<<n)-1
sys.setrecursionlimit(10000)
def dfs(unv,cur):
    if unv==0: return adj[cur]&1
    c=adj[cur]&unv
    while c:
        w=(c&-c).bit_length()-1; c&=c-1
        nu=unv&~(1<<w); av=nu|(1<<w)|1
        ok=True; u=nu
        while u:
            v=(u&-u).bit_length()-1; u&=u-1
            if bin(adj[v]&av).count("1")<2: ok=False;break
        if ok and dfs(nu,w): return True
    return False
print("hamiltonian",dfs(full&~1,0))
