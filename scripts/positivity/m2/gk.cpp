// m=2, any k: Omega=sum_{i1<..<ik} det(M)^2/prod(<Y1i><Yii+1><Yi+1 1>), M_{as}=<Y_1..(s omitted)..Y_k 1 i_a i_a+1>. Min of Q/width^2, Q=(log)''-(log)'^2/(k+2)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <cstring>
using namespace std; typedef long double R; int n,k;
struct J{R a,b,c;}; J operator*(J p,J q){return {p.a*q.a,p.a*q.b+p.b*q.a,p.a*q.c+p.b*q.b+p.c*q.a};}
J operator+(J p,J q){return {p.a+q.a,p.b+q.b,p.c+q.c};} J operator-(J p,J q){return {p.a-q.a,p.b-q.b,p.c-q.c};}
J inv(J p){R r=p.b/p.a;return {1/p.a,-r/p.a,r*r/p.a};}
R det(vector<const R*>v){int m=v.size();R A[8][8],d=1;for(int i=0;i<m;i++)memcpy(A[i],v[i],m*sizeof(R));
  for(int c=0;c<m;c++){int q=c;for(int r=c;r<m;r++)if(fabsl(A[r][c])>fabsl(A[q][c]))q=r;if(A[q][c]==0)return 0;if(q!=c){for(int j=0;j<m;j++)swap(A[q][j],A[c][j]);d=-d;}d*=A[c][c];
    for(int r=c+1;r<m;r++){R f=A[r][c]/A[c][c];for(int j=c;j<m;j++)A[r][j]-=f*A[c][j];}}return d;}
void posmat(int k,const R*x,R M[][12]){for(int i=0;i<k;i++)for(int j=0;j<n;j++)M[i][j]=(i==j);R f[8][12];
  for(int i=0;i<k;i++){for(int r=i;r<k;r++)for(int c=0;c<n-k;c++){R s=0,W=x[r*(n-k)+c];if(r==i&&c==0)s+=W;if(c>0)s+=f[r][c-1]*W;if(r>i)s+=f[r-1][c];f[r][c]=s;}
    for(int j=0;j<n-k;j++)M[i][k+j]=((k-1-i)&1?-1:1)*f[k-1][j];}
  for(int i=0;i<k;i++)for(int j=0;j<n;j++)M[i][j]*=x[k*(n-k)+j];}
J om(R Z[][8],R Y[][8],R*V,int b){ // base point b
  auto br=[&](int i,int j){vector<const R*>v;for(int s=0;s<k;s++)v.push_back(Y[s]);v.push_back(Z[i]);v.push_back(Z[j]);R a=det(v);v[0]=V;return J{a,det(v),0};};
  vector<vector<J>>M(n);vector<J>D(n);
  for(int e=1;e<n-1;e++){int i=(b+e)%n,j=(b+e+1)%n;D[e]=inv(br(b,i))*inv(br(i,j))*inv(br(j,b));
    for(int s=0;s<k;s++){vector<const R*>v;for(int r=0;r<k;r++)if(r!=s)v.push_back(Y[r]);v.push_back(Z[b]);v.push_back(Z[i]);v.push_back(Z[j]);R a=det(v),c=0;if(s>0){v[0]=V;c=det(v);}M[e].push_back({a,c,0});}}
  J S={0,0,0};vector<int>I(k);
  auto add=[&]{J d;auto m=[&](int a,int s){return M[I[a]][s];};
    if(k==1)d=m(0,0);else if(k==2)d=m(0,0)*m(1,1)-m(0,1)*m(1,0);
    else d=m(0,0)*(m(1,1)*m(2,2)-m(1,2)*m(2,1))-m(0,1)*(m(1,0)*m(2,2)-m(1,2)*m(2,0))+m(0,2)*(m(1,0)*m(2,1)-m(1,1)*m(2,0));
    d=d*d;for(int a=0;a<k;a++)d=d*D[I[a]];S=S+d;};
  if(k==1)for(I[0]=1;I[0]<n-1;I[0]++)add();
  if(k==2)for(I[0]=1;I[0]<n-1;I[0]++)for(I[1]=I[0]+1;I[1]<n-1;I[1]++)add();
  if(k==3)for(I[0]=1;I[0]<n-1;I[0]++)for(I[1]=I[0]+1;I[1]<n-1;I[1]++)for(I[2]=I[1]+1;I[2]<n-1;I[2]++)add();
  return S;}
long rej=0;
R val(const vector<R>&l){int p=k+2,a=p*(n-p)+n,b=k*(n-k)+n;vector<R>x(l.size());for(int i=0;i<a+b;i++)x[i]=expl(l[i]);
  R Zt[8][12],C[8][12],Z[12][8],Y[8][8]={},V[8]={};posmat(p,&x[0],Zt);posmat(k,&x[a],C);
  for(int i=0;i<n;i++)for(int j=0;j<p;j++){Z[i][j]=Zt[j][i];for(int s=0;s<k;s++)Y[s][j]+=C[s][i]*Z[i][j];V[j]+=l[a+b+i]*Z[i][j];}
  R lo=1e300L,hi=-1e300L;for(int i=0;i<n;i++){vector<const R*>v;for(int s=0;s<k;s++)v.push_back(Y[s]);v.push_back(Z[i]);v.push_back(Z[(i+1)%n]);R c=det(v);v[0]=V;R u=det(v)/c;lo=min(lo,u);hi=max(hi,u);}
  R w=hi-lo;if(!(w>1e-6L*(fabsl(hi)+fabsl(lo))))return 9;
  auto q=[&](int b){J s=om(Z,Y,V,b);R l1=s.b/s.a,l2=2*s.c/s.a-l1*l1;return (l2-l1*l1/(k+2))/(w*w);};
  R q0=q(0),q1=q(n/2);if(!(fabsl(q0-q1)<1e-3L*fabsl(q0)+1e-9L)){rej++;return 9;}return q0;}
int main(int c,char**v){k=atoi(v[1]);n=atoi(v[2]);int seed=atoi(v[3]);double T=atof(v[4]);R box=atof(v[5]);mt19937_64 g(seed);normal_distribution<double>N;uniform_real_distribution<double>U;
  int p=k+2,d=p*(n-p)+n+k*(n-k)+n+n;R best=9;vector<R>bx;auto t0=chrono::steady_clock::now();auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};long ev=0;int st=0;
  while(el()<T){vector<R>x(d),y;for(auto&q:x)q=N(g);R f=val(x);R s=.5;int fail=0;st++;
    while(s>1e-5&&el()<T){y=x;for(int i=0;i<d;i++)if(U(g)<.3){y[i]+=s*N(g);if(i<d-n)y[i]=max(-box,min(box,y[i]));}R q=val(y);ev++;if(q<f){f=q;x=y;fail=0;s=min(s*1.3L,(R)1);}else if(++fail%60==0)s*=.7;}
    if(f<best){best=f;bx=x;}}
  printf("k%d n%d seed %d box %.1Lf starts %d evals %ld rejected %ld best %.6Le\n",k,n,seed,box,st,ev,rej,best);
  char nm[64];sprintf(nm,"g%d_%d_%d.txt",k,n,seed);FILE*o=fopen(nm,"w");for(auto q:bx)fprintf(o,"%.15Lf ",q);fclose(o);}
