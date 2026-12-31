from pscan import *
from spur import case as randomcase
from collections import Counter
import json
from bcfw import value,diff
import time,sys
def tests():
    rng=np.random.default_rng(127)
    for d,e in [(-3,-2),(-3,-1),(-3,1),(-3,2),(-2,-2),(-2,-1),(-2,1),(-2,2),(-1,-2),(-1,-1),(-1,1)]:
        for i in range(10,61):yield 'positive spurious',*case(2.**-i,d=d,e=e),0
    for i in range(5,55):yield 'mixed spurious',*randomcase(2.**-i),0
    for i in range(1,53):yield 'physical',np.triu(np.ones((5,5))),[[1,2,3,4,np.longdouble(4)+2.**-i]],0
    for j in range(10):
        for i in range(4,51,2):
            A=rng.integers(-12,13,size=(6,5)).astype(float);A[-1]=A[0]+A[1]-A[2]+2.**-i*A[-1]
            yield 'physical mix',A[:5],A[5:],0
    for K in range(1,9):
        n=m=K+4
        for j in range(70 if K<6 else 14):
            Z=rng.integers(-60,61,(n,m))/32
            Y=rng.integers(-60,61,(K,m))/64 if j%2==0 else np.eye(K,m)
            if K>5: Z/=2
            yield 'top'+str(K),Z,Y,0
            if j<10:yield 'scale'+str(K),np.ldexp(Z,rng.integers(-90,91,(n,1))),Y,0
    for n in range(6,10):
        for j in range(200):
            Z=rng.integers(-60,61,(n,5))/8;Y=rng.integers(-60,61,(1,5))/8
            yield 'generic NMHV',Z,Y,0
            if j%4==0:yield 'scale NMHV',np.ldexp(Z,rng.integers(-350,351,(n,1))),Y,0
    for j in range(220):
        K=int(rng.integers(2,5));m=K+4
        A=rng.integers(-15,16,(m+K,m))/4
        A[-1]=A[-2]+2.**-int(rng.integers(5,51))*A[-1]
        yield 'near rank loss',A[:m],A[m:],0
def run():
    T=time.time();counts=Counter();out=[]
    for ii,(name,Z,Y,k) in enumerate(tests()):
        legs.clear();counts[name,'tried']+=1
        try: answer=gradient(Z,Y,k)
        except (ValueError,ArithmeticError) as err:counts[name,type(err).__name__]+=1;continue
        try:
            v,G=topnmhv(Z,Y)
            if not v:print('ZERO',ii);continue
            st=stats(answer,v,G)
        except ArithmeticError:print('skip',ii);continue
        counts[name,'checked']+=1
        out.append((ii,name,st,len(legs)))
        if st[0]>10*st[3] or (name.startswith('generic') and st[1]>1e-13) or (st[1]>1 and 'spurious' not in name):
            print('odd',ii,name,st,flush=True)
    for name in sorted(set(k[0] for k in counts)):
        sel=[r[2] for r in out if r[1]==name]
        print(name,[counts[name,k] for k in ('tried','checked','ArithmeticError','ValueError')], 'maxV/est,maxGrad,maxGrad/est,>1e-13',max((s[0]/s[3] for s in sel),default=None), max((s[1] for s in sel),default=None),max((s[4] for s in sel),default=None),sum(s[1]>1e-13 for s in sel))
    print('total',ii+1,len(out),'time',time.time()-T)
    print('worst',max(out,key=lambda r:r[2][4]),max(out,key=lambda r:r[2][1]),max(out,key=lambda r:r[2][0]/r[2][3]))
    json.dump(out,open('survey.json','w'))
if __name__=='__main__':run()
