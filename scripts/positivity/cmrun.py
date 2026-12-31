from cm import *
ctl=sys.argv[1]=='ctl'; mode,n,K,seed=('tree' if ctl else sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); rng=random.Random(seed); T=time.time()+40
c=defaultdict(Counter); wit={}
while time.time()<T:
    AB=None
    if n>K+4: Z=[list(r) for r in zip(*tp(K+4,n,rng))]; CD=tp(K+2,n,rng); Y=mul(CD[:K],Z); AB=mul(CD[K:],Z); f=K
    else:
        f=rng.randrange(K+1); z,ab=sample(n,f,rng,1); Z,Y,AB=lift(z,ab)
    use=AB if mode=="loop" else None
    try: ch=chord([list(r) for r in Z],[list(r) for r in Y],rng,use)
    except ZeroDivisionError: continue
    Y0,V,e1,e2,b1,b2=ch
    if any(b<0 for b in b1+b2): c['bad chord',0,0]['x']+=1; continue
    for k1 in (range(K+1) if n==K+4 or mode!="tree" else range(K//2+1)):
        try: N=numerator(Z,Y0,V,e1,e2,b1,b2,k1,use)
        except (ZeroDivisionError,ArithmeticError) as e: c['f=%d'%f,k1,'err'][str(e)[:20]]+=1; continue
        if N[-1]!=0: c['f=%d'%f,k1,'degree']['BAD']+=1; continue
        al=[a/b for a,b in zip(b1,b2) if b]
        if len(set(al))<len(al): c['f=%d'%f,k1]['coincident poles, skipped']+=1; continue
        if ctl:                            # control: one coefficient of the numerator changed by 10%
            i=rng.randrange(len(N)-1); N=[a*F(11,10) if j==i else a for j,a in enumerate(N)]
        res=laplace(N,b1,b2)
        m,x=mu_min(res); ok=m>-Dc(10)**-50
        c['f=%d'%f,k1]['CM' if ok else 'not CM']+=1
        if not ok and (f,k1) not in wit or (not ok and m<wit[f,k1][0]): wit[f,k1]=(m,x)
print("CONTROL" if ctl else mode,"n",n,"K",K)
for k in sorted(c,key=str): print("  ",k,dict(c[k]))
print("   worst mu/|mu|:",{k:"%.2e"%v[0] for k,v in wit.items()})
