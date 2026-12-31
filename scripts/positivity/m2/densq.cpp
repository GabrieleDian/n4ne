// m=2,k=2: density mu(w0) of the inverse Laplace transform of Omega restricted to the plane of Y1 (Y2 fixed), by iterated residues. min of mu/sum|terms|
#include <cstdio>
#include <quadmath.h>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
using namespace std; typedef __float128 R; int n;
struct V3{R x[3];}; R dot(const V3&a,const V3&b){return a.x[0]*b.x[0]+a.x[1]*b.x[1]+a.x[2]*b.x[2];}
V3 cr(const V3&a,const V3&b){return {{a.x[1]*b.x[2]-a.x[2]*b.x[1],a.x[2]*b.x[0]-a.x[0]*b.x[2],a.x[0]*b.x[1]-a.x[1]*b.x[0]}};}
R det4(const R*a,const R*b,const R*c,const R*d){auto m=[&](int i,int j,const R*x,const R*y){return x[i]*y[j]-x[j]*y[i];};
  return m(0,1,a,b)*m(2,3,c,d)-m(0,2,a,b)*m(1,3,c,d)+m(0,3,a,b)*m(1,2,c,d)+m(1,2,a,b)*m(0,3,c,d)-m(1,3,a,b)*m(0,2,c,d)+m(2,3,a,b)*m(0,1,c,d);}
void posmat(int k,const R*x,R M[][12]){R f[4][12];for(int i=0;i<k;i++)for(int j=0;j<n;j++)M[i][j]=(i==j);
  for(int i=0;i<k;i++){for(int r=i;r<k;r++)for(int c=0;c<n-k;c++){R s=0,W=x[r*(n-k)+c];if(r==i&&c==0)s+=W;if(c>0)s+=f[r][c-1]*W;if(r>i)s+=f[r-1][c];f[r][c]=s;}
    for(int j=0;j<n-k;j++)M[i][k+j]=((k-1-i)&1?-1:1)*f[k-1][j];}
  for(int i=0;i<k;i++)for(int j=0;j<n;j++)M[i][j]*=x[k*(n-k)+j];}
int flip=0; // positive control: flip the sign of one local term
R val(const vector<R>&l,R*raw=0){int a=4*(n-4)+n,b=2*(n-2)+n;vector<R>x(l.size());for(size_t i=0;i<l.size();i++)x[i]=expq(l[i]);
  R Zt[4][12],C[2][12],Z[12][4],Y[2][4]={};posmat(4,&x[0],Zt);posmat(2,&x[a],C);
  for(int i=0;i<n;i++)for(int j=0;j<4;j++){Z[i][j]=Zt[j][i];Y[0][j]+=C[0][i]*Z[i][j];Y[1][j]+=C[1][i]*Z[i][j];}
  // slice coordinates: Y1=(y0,y1,y2) along e_p, p != pivot of Y2 (component of largest modulus is removed)
  int pv=0;for(int j=1;j<4;j++)if(fabsq(Y[1][j])>fabsq(Y[1][pv]))pv=j;int id[3],c=0;for(int j=0;j<4;j++)if(j!=pv)id[c++]=j;
  auto lin=[&](const R*p,const R*q){V3 v;for(int j=0;j<3;j++){R e[4]={0,0,0,0};e[id[j]]=1;v.x[j]=det4(e,Y[1],p,q);}return v;};
  V3 y0;for(int j=0;j<3;j++)y0.x[j]=Y[0][id[j]]-Y[0][pv]/Y[1][pv]*Y[1][id[j]];
  V3 w[12],w0={{0,0,0}};for(int i=0;i<n;i++){w[i]=lin(Z[i],Z[(i+1)%n]);if(i==n-1)for(R&q:w[i].x)q=-q;R s=dot(w[i],y0);if(!(s>0))return 9;for(int j=0;j<3;j++)w0.x[j]+=x[a+b+i]*w[i].x[j]/s;}
  struct T{V3 L;int i,j;};vector<T>t; auto bb=[&](const R*P,int i){return det4(P,Z[i-1],Z[i],Z[i+1]);};
  for(int i=1;i<n-1;i++)for(int j=i+1;j<n-1;j++){R cc=-det4(Z[n-1],Z[0],Z[i],Z[j]);V3 L;for(int q=0;q<3;q++){R e[4]={0,0,0,0};e[id[q]]=1;L.x[q]=cc*(bb(e,i)*bb(Y[1],j)-bb(Y[1],i)*bb(e,j));}
    if(!(dot(L,y0)>0))return 9;if(flip&&i==1&&j==n-2)for(R&q:L.x)q=-flip*q;t.push_back({L,i,j});}
  auto Num=[&](const V3&y){R s=0;for(auto&q:t){R p=dot(q.L,y);for(int k=0;k<n-1;k++)if(k!=q.i-1&&k!=q.i&&k!=q.j-1&&k!=q.j)p*=dot(w[k],y);
      if(q.j==q.i+1){/* pole w_i squared */ int k=q.i;R d=dot(w[k],y);p=NAN;(void)d;}s+=p;}return s;};
  // j=i+1: i-bar cap j-bar is proportional to (i i+1), cancel one w_i: L=lam*w_i
  vector<R>lam(t.size(),0);for(size_t q=0;q<t.size();q++)if(t[q].j==t[q].i+1)lam[q]=dot(t[q].L,y0)/dot(w[t[q].i],y0);
  auto Nu=[&](const V3&y){R s=0;for(size_t e=0;e<t.size();e++){auto&q=t[e];R p=lam[e]!=0?lam[e]:dot(q.L,y);for(int k=0;k<n-1;k++)if(k!=q.i-1&&k!=q.i&&k!=q.j-1&&k!=q.j)p*=dot(w[k],y);s+=p;}return s;};
  // chart w0.y=1: basis e1,e2 of ker w0 and base point c=y0/(w0.y0)
  int p=0;for(int j=1;j<3;j++)if(fabsq(w0.x[j])>fabsq(w0.x[p]))p=j;V3 E[2];c=0;for(int j=0;j<3;j++)if(j!=p){E[c]={{0,0,0}};E[c].x[j]=1;E[c].x[p]=-w0.x[j]/w0.x[p];c++;}
  R J=1/fabsq(w0.x[p]);R s0=dot(w0,y0);V3 cc;for(int j=0;j<3;j++)cc.x[j]=y0.x[j]/s0;
  R S=0,A=0;for(int i=0;i<n;i++){R al=dot(w[i],E[0]);if(!(al>0))continue;for(int j=0;j<n;j++)if(j!=i){
      R bt=dot(w[j],E[1])-dot(w[j],E[0])*dot(w[i],E[1])/al, g=dot(w[j],cc)-dot(w[j],E[0])*dot(w[i],cc)/al;R u2=-g/bt;if(!(u2<0))continue;R u1=-(dot(w[i],cc)+dot(w[i],E[1])*u2)/al;
      V3 y;for(int q=0;q<3;q++)y.x[q]=cc.x[q]+u1*E[0].x[q]+u2*E[1].x[q];R r=Nu(y)/(al*bt);for(int k=0;k<n;k++)if(k!=i&&k!=j)r/=dot(w[k],y);S+=r;A+=fabsq(r);}}
  if(raw){raw[0]=S*J;}
  return A>0?S/A:9;}
int main(int c,char**v){n=atoi(v[1]);int seed=atoi(v[2]);double Tm=atof(v[3]);R box=atof(v[4]);flip=c>5?atoi(v[5]):0;mt19937_64 g(seed);normal_distribution<double>N;uniform_real_distribution<double>U;
  int d=4*(n-4)+n+2*(n-2)+n+n;R best=9;vector<R>bx;auto t0=chrono::steady_clock::now();auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};long ev=0,rn=0,neg=0,bad=0;int st=0;
  for(int q=0;q<20000;q++){vector<R>x(d);for(auto&z:x)z=N(g);R f=val(x);if(f==9){bad++;continue;}rn++;if(f<-1e-18Q)neg++;}
  while(el()<Tm){vector<R>x(d),y;for(auto&q:x)q=N(g);R f=val(x);R s=.5;int fail=0;st++;
    while(s>1e-4&&el()<Tm){y=x;for(int i=0;i<d;i++)if(U(g)<.3){y[i]+=s*(R)N(g);y[i]=fmaxq(-box,fminq(box,y[i]));}R q=val(y);ev++;if(q<f){f=q;x=y;fail=0;s=fminq(s*1.3Q,1);}else if(++fail%60==0)s*=.7;}
    if(f<best){best=f;bx=x;}}
  printf("n%d seed %d flip %d random %ld negative %ld skipped %ld | starts %d evals %ld min mu/sum|terms| %.3e\n",n,seed,flip,rn,neg,bad,st,ev,(double)best);
  char nm[64];sprintf(nm,"d%d_%d_%d.txt",n,seed,flip);FILE*o=fopen(nm,"w");for(auto q:bx)fprintf(o,"%.17g ",(double)q);fclose(o);}
