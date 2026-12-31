from positive import *
import importlib
g=importlib.import_module("n4ne.gradient")
original=g._call
legs=[]
def record(*args):
    v,gr,err=original(*args)
    legs.append(err);return v,gr,err
g._call=record
if __name__=='__main__':
    out=[]
    for d,e in [(-3,-2),(-3,-1),(-3,1),(-3,2),(-2,-2),(-2,-1),(-2,1),(-2,2),(-1,-2),(-1,-1),(-1,1)]:
        for i in range(10,61):
            h=2.**-i
            Z,Y=case(h,d=d,e=e)
            legs.clear()
            try:ans=gradient(Z,Y)
            except ArithmeticError: continue
            st=stats(ans,*topnmhv(Z,Y))
            out.append((st[4],st[1],d,e,i,st,legs.copy()))
    print('total',11*51,'accepted',len(out))
    for k in (0,1):print(*sorted(out,key=lambda a:a[k])[-3:],sep='\n')
    print('good',max([a for a in out if len(a[-1])==1],key=lambda a:a[1]))
