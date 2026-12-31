from exact import *
from n4ne import gradient
def case(h,a=-1,b=2,c=-3,d=1,e=-2,f=-1):
    return [[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1],[1,a,b,c,h],[1,h,d,e,f]],[[1,0,0,0,0]]
def physical(Z,Y):
    return [det(Y+[Z[i],Z[i+1],Z[j],Z[(j+1)%6]]) for i in range(4) for j in range(i+2,6) if (j+1)%6!=i]
if __name__=='__main__':
    Z,Y=case(0); print(physical(Z,Y),[det(I) for I in combinations(Z,5)])
    for d in [-3,-2,-1,1]:
        for e in [-2,-1,1,2]:
            Z,Y=case(0,d=d,e=e); print(d,e,physical(Z,Y))
