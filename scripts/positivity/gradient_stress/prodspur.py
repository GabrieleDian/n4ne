from products import *
from positive import case
from collections import Counter
if __name__=='__main__':
    out=[];counts=Counter()
    for d,e in [(-1,1),(-2,-2),(-2,1),(-3,1),(-3,-1)]:
        for i in range(10,55):
            h=2.**-i
            X,_=case(h,d=d,e=e)
            Z=np.array([[int(t==5),int(t==4)]+x[1:] for t,x in enumerate(X)])
            Y=np.eye(2,6)
            legs.clear();counts['tried']+=1
            try:v,g,b,err=gradient(Z,Y,1)
            except ArithmeticError: continue
            counts['returned']+=1
            D=np.vstack((g,b));I=np.unravel_index(abs(D).argmax(),D.shape)
            U=np.zeros_like(D);U[I]=1
            val=value(Z,Y,1);de=diff(Z,Y,1,U[:6],U[6:],Q(1,2**94))
            assert val and de
            ev=float(abs(q(v)/val-1));ed=float(abs(q(D[I])/de-1))
            out.append((d,e,i,err,ev,ed,ed/err,len(legs),tuple(map(int,I)),float(D[I]),float(de)))
    print(counts)
    print(max(out,key=lambda a:a[6]),max(out,key=lambda a:a[5]),max(out,key=lambda a:a[4]/a[3]))
    json.dump(out,open('prodspur.json','w'))
