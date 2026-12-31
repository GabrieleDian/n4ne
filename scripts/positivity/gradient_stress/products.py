from bcfw import *
from pscan import gradient, legs
import time,sys,json
def tests():
    rng=np.random.default_rng(16)
    for n,K,k,N in [(6,2,1,100),(7,2,1,80),(7,3,1,65),(8,3,1,40),(8,4,2,24),(9,3,1,10),(9,4,2,5),(9,5,1,6),(10,6,1,2),(11,7,1,1),(12,8,1,1)]:
        for i in range(N):
            Z=rng.integers(-31,32,(n,K+4))/16
            Y=rng.integers(-31,32,(K,K+4))/32
            if i%7==3:Z=np.ldexp(Z,rng.integers(-110,111,(n,1)))
            if i%7==4:Z[3]=Z[0]+Z[1]-Z[2]+2.**-int(rng.integers(10,32))*Z[3]
            if i%7==5:Z[4]=Z[0]+Z[1]-Z[2]+2.**-int(rng.integers(10,32))*Z[4]
            if K>5:Y=np.eye(K,K+4);Z*=0.5
            yield Z,Y,k if i%2==0 else K-k,i%7
def run():
    T=time.time();counts={};out=[]
    for ii,(Z,Y,k,j) in enumerate(tests()):
        n=len(Z);K=len(Y);legs.clear()
        if (n,K) not in counts:print(ii,n,K,time.time()-T,flush=True)
        a=counts.setdefault((n,K),[0,0,0])
        a[0]+=1
        try:v,g,h,e=gradient(Z,Y,k)
        except ArithmeticError:a[1]+=1;continue
        # component of largest absolute size, rational central difference along its scaled row
        D=np.vstack((g,h));I=np.unravel_index(abs(D).argmax(),D.shape)
        direction=np.zeros_like(D);direction[I]=np.max(abs((Z if I[0]<n else Y)[I[0] if I[0]<n else I[0]-n]))
        U,V=direction[:n],direction[n:]
        try:
            true=value(Z,Y,k); df=diff(Z,Y,k,U,V,Q(1,2**94))
            er=float(abs(q(D[I])*q(direction[I])/df-1));ev=float(abs(q(v)/true-1))
        except ZeroDivisionError:a[2]+=1;continue
        if er>1e-12:
            df2=diff(Z,Y,k,U,V,Q(1,2**118))
            print('odd',ii,n,K,k,j,ev,er,e,er/e,'check',float(abs(df2/df-1)),flush=True)
        out.append((ii,n,K,k,j,ev,er,e,er/e,len(legs)))
        if ii%20==0:json.dump(out,open('prods.json','w'))
    print('total',ii+1,len(out),'time',time.time()-T,counts)
    print('worst',max(out,key=lambda a:a[8]),max(out,key=lambda a:a[6]),max(out,key=lambda a:a[5]/a[7]))
    json.dump(out,open('prods.json','w'))
if __name__=='__main__':run()
