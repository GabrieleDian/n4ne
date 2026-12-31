import pos, sys, random, time
from pos import *
from collections import Counter, defaultdict
mode,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); rng=random.Random(seed); T=time.time()+45
def sgn(Z,Y,k1,AB):
    poles=0
    for q in (2**61-1,2**31-1,10**9+7):
        try: product(Z,Y,k1,q,loop=AB)
        except ZeroDivisionError: poles+=1
    if poles==3: return 'pole'
    v=over_Q(lambda p: product(Z,Y,k1,p,loop=AB))
    return '+' if v>0 else '-' if v<0 else '0'
def wide(k,m,rng):       # totally positive with entries spread over orders of magnitude
    M=[[int(i==j) for j in range(m)] for i in range(m)]
    for up in (0,1):
        for s in range(m-1):
            for i in range(m-1,s,-1):
                c=rng.choice([1,2,7,40,300])
                if up:
                    for r in M: r[i]+=c*r[i-1]
                else: M[i]=[a+c*b for a,b in zip(M[i],M[i-1])]
    return M[:k] if k else []
cnt=defaultdict(Counter); bad=0; pts=0
if mode in("in","out"):
    K=n-4
    while time.time()<T:
        if mode=="in":
            pos.tp=wide if pts//(K+1)%2 and n<8 else tp0 if 'tp0' in globals() else pos.tp
            if 'tp0' not in globals(): tp0=pos.tp
            f=pts%(K+1); z,ab=sample(n,f,rng,1); g=data(z,ab)
            if not(g[0]==f and g[1] and g[2]=={f%2==1} and g[3]==f+2 and g[4]): bad+=1; pts+=1; continue
            key=f
        else:                               # control: generic points, not in the geometry
            z=[[rng.randint(-60,60) for _ in range(4)] for _ in range(n)]; ab=[[rng.randint(-60,60) for _ in range(4)] for _ in range(2)]
            if det(z[:4])==0: continue
            key='generic'
        Z,Y,AB=lift(z,ab); pts+=1
        for k1 in range(K+1):
            if n>8 and time.time()>T: break
            for l in (None,AB): cnt[('tree' if l is None else 'loop'),key,k1][sgn(Z,Y,k1,l)]+=1
else:                                       # non-maximal: positive Z, random Y of degree K, sorted by geometry
    K=int(mode[1:]); tries=0
    while time.time()<T:
        Zt=[list(r) for r in zip(*tp(K+4,n,rng))]
        for _ in range(30):
            C=[[rng.randint(-40,60) for _ in range(n)] for _ in range(K)]; Y=mul(C,Zt); tries+=1
            P=null(Y)
            if len(P)!=4: continue
            z=[[sum(a*b for a,b in zip(p,r)) for p in P] for r in Zt]
            if det(z[:4])<0:
                for r in z: r[0]=-r[0]
            d=data(z,z[:2]); inside=d[1] and len(d[2])==1 and d[2]=={d[0]%2==1}
            if not inside and rng.random()>.02: continue
            pts+=1
            I=[[int(i==j) for j in range(K+4)] for i in range(K+4)]
            if det(Y+Zt[:4])<0: Y[0]=[-x for x in Y[0]]
            for k1 in range(K+1): cnt['tree',d[0] if inside else 'outside',k1][sgn(Zt,Y,k1,None)]+=1
print(mode,"n",n,"points",pts,"not in the geometry",bad)
tot=defaultdict(Counter)
for (a,b,c),v in cnt.items(): tot[a,b if mode!="in" else "inside",c]+=v
for key in sorted(tot,key=str): print("  ",key,dict(tot[key]))
