// Threads only for large matrices: a forked worker hangs in a parallel region if its parent has already used one.
// reduced row echelon form mod p < 2^31, in place, row-major uint32; returns the rank, piv[] = pivot columns
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint64_t pw(uint64_t a,uint64_t e,uint64_t p){uint64_t r=1;for(;e;e>>=1){if(e&1)r=r*a%p;a=a*a%p;}return r;}
int64_t rref(uint32_t*A,int64_t R,int64_t C,uint32_t p,int64_t*piv,int full){
  int64_t r=0; double ip=1.0/p;
  uint32_t*t=malloc(4*C);
  for(int64_t c=0;c<C&&r<R;c++){
    int64_t q=r; while(q<R&&!A[q*C+c])q++; if(q==R)continue;
    if(q!=r){memcpy(t,A+q*C,4*C);memcpy(A+q*C,A+r*C,4*C);memcpy(A+r*C,t,4*C);}
    uint32_t*P=A+r*C; uint64_t iv=pw(P[c],p-2,p); for(int64_t j=c;j<C;j++)P[j]=P[j]*iv%p;
    #pragma omp parallel for schedule(static) if (R * C > 4000000)
    for(int64_t i=full?0:r+1;i<R;i++){ if(i==r)continue; uint32_t*Q=A+i*C; uint64_t f=Q[c]; if(!f)continue; f=p-f;
      for(int64_t j=c;j<C;j++){ uint64_t x=f*P[j]+Q[j]; int64_t k=(int64_t)((double)(int64_t)x*ip); int64_t y=(int64_t)x-k*(int64_t)p;
        y+=(y>>63)&p; y-=p; y+=(y>>63)&p; Q[j]=(uint32_t)y; } }
    piv[r++]=c; }
  free(t); return r; }
