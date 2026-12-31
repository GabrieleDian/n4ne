from exact import *
from n4ne import gradient
def case(h,abc=(1,2,3,4,5,6,7,8,9,10,11,12)):
    a,b,c,d,e,f,l,m,n,o,p,r=abc
    return [[a,1,0,0,0],[b,0,0,1,0],[c,0,1,0,0],[d,0,0,0,1],[e,l,m,n,h],[f,h,o,p,r]],[[1,0,0,0,0]]
if __name__=='__main__':
    for i in range(5,55):
        Z,Y=case(2.**-i)
        try:
            ans=gradient(Z,Y); print(i,float(ans[0]),stats(ans,*topnmhv(Z,Y)))
        except ArithmeticError as e: print(i,e)
    for K in range(1,9):
        R=np.random.default_rng(K)
        Z,Y=R.integers(-9,10,size=(4+2*K,4+K)).tolist()[:K+4],R.integers(-9,10,size=(K,4+K)).tolist()
        try:
            ans=gradient(Z,Y); print('K',K,ans[0],stats(ans,*topnmhv(Z,Y)))
        except ArithmeticError as e: print(K,e)
