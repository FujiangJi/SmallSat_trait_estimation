// One thread per EMIT cell and draw. Accumulate in float64 before reduction across cells.
#include <cuda_runtime.h>
#include <math.h>
constexpr int F=48;
__global__ void stats_kernel(const int C,const int K,const int *off,const unsigned char *act,
 const float *ys,const float *pred,const float *emit,const int mode,
 double *data, float *corr, float *avg) {
 const int v=blockIdx.x*blockDim.x+threadIdx.x;
 const int c=blockIdx.y;
 if(v>=K)return;
 const int i0=off[c],i1=off[c+1];
 double n=0,y=0,yy=0,a=0,aa=0,ay=0,b=0,bb=0,by=0;
 int ca=0,da=0,cb=0,db=0;
 double ymin=1.e99,ymax=-1.e99;
 for(int i=i0;i<i1;++i){
    const double t=ys[i*K+v];
    if(t<0)continue;
    n+=1.; y+=t; yy+=t*t; ymin=fmin(t,ymin); ymax=fmax(t,ymax);
    if(mode==0)continue;
    const double x=pred[i*K],z=pred[i*K+v];
    a+=x;aa+=x*x;ay+=x*t;
    b+=z;bb+=z*z;by+=z*t;
    // Strict percentage comparisons, preserving the original float32 threshold convention.
    const float e1=t>0?float(100.*fabs(x-t)/t):INFINITY;
    const float e2=t>0?float(100.*fabs(z-t)/t):INFINITY;
    ca+=e1<20.f;da+=e1<30.f;cb+=e2<20.f;db+=e2<30.f;
 }
 const double inv=n>0?1./n:0.;
 const double m=y*inv;
 const bool common=n>0 && act[c];
 if(mode==0){a=emit[c*K];b=emit[c*K+v];}
 const double u=mode?a*inv:a,w=mode?b*inv:b;
 double *out=data+c*K*F+v;
 #define P(I,Z) out[(I)*K]=(Z)
 P(0,n);P(1,y);P(2,yy);P(3,a);P(4,aa);P(5,ay);P(6,ca);P(7,da);
 P(8,b);P(9,bb);P(10,by);P(11,cb);P(12,db);
 P(13,common);P(14,common?m:0.);P(15,common?m*m:0.);
 P(16,common?u:0.);P(17,common?u*u:0.);P(18,common?u*m:0.);
 P(19,common?w:0.);P(20,common?w*w:0.);P(21,common?w*m:0.);
 const double dy=n*yy-y*y,dx=n*aa-a*a,dz=n*bb-b*b;
 const double va=n*ay-a*y,vb=n*by-b*y;
 const bool ok1=mode&&common&&dy>0&&dx>0;
 const bool ok2=mode&&common&&dy>0&&dz>0;
 P(22,ok1&&n==144);P(23,ok1&&n==144&&va<0);
 P(24,ok2&&n==144);P(25,ok2&&n==144&&vb<0);
 P(26,ok1&&n>=72);P(27,ok1&&n>=72&&va<0);
 P(28,ok2&&n>=72);P(29,ok2&&n>=72&&vb<0);
 P(30,ymin);P(31,ymax);P(32,common?m:1.e99);P(33,common?m:-1.e99);
 P(34,ok1&&n==144?va/sqrt(dy*dx):0.);P(35,ok2&&n==144?vb/sqrt(dy*dz):0.);
 // Within-cell sums of squared errors after removing each cell's mean.
 P(36,ok1&&n==144?(dy+dx-2.*va)*inv:0.);
 P(37,ok2&&n==144?(dy+dz-2.*vb)*inv:0.);
 P(38,ok1&&n==144?dy*inv:0.);P(39,ok2&&n==144?dy*inv:0.);
 P(40,ok1&&n==144?dx*inv:0.);P(41,ok2&&n==144?dz*inv:0.);
 P(42,ok1&&n==144?va*inv:0.);P(43,ok2&&n==144?vb*inv:0.);
 P(44,common&&fabs(u-m)<fabs(emit[c*K]-m));P(45,common&&fabs(w-m)<fabs(emit[c*K+v]-m));
 P(46,common&&fabs(u-m)==fabs(emit[c*K]-m));P(47,common&&fabs(w-m)==fabs(emit[c*K+v]-m));
 if(mode==2){
    int k=c*K+v;
    corr[k]=ok1?float(va/sqrt(dy*dx)):NAN;
    corr[k+C*K]=ok2?float(vb/sqrt(dy*dz)):NAN;
    avg[k]=common?float(m):NAN;avg[k+C*K]=common?float(w):NAN;
 }
}
extern "C" int tile(int C,int K,int *off,unsigned char *act,float *y,float *pred,float *em,int mode,double *out,
 float *corr,float *avg,cudaStream_t stream){
 dim3 grid((K+127)/128,C);
 stats_kernel<<<grid,128,0,stream>>>(C,K,off,act,y,pred,em,mode,out,corr,avg);
 return cudaGetLastError();
}
