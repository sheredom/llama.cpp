#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace glim {
// One warp per (output channel, 256 weights). Output: [16 rows][group][64 K][lane].
__global__ void repack(const unsigned char *raw,uint4 *w,float2 *ws,int groups,int *bad){
    int r=blockIdx.x,g=blockIdx.y,l=threadIdx.x;
    auto b=raw+((size_t)r*groups+g)*144;
    if(l==0){
        auto s=b+4;int sc=s[0]&63,mn=s[4]&63;
        for(int j=0;j<4;j++) if((s[j]&63)!=sc || (s[4+j]&63)!=mn || ((s[8+j]&15)|((s[j]>>6)<<4))!=sc || ((s[8+j]>>4)|((s[4+j]>>6)<<4))!=mn) atomicExch(bad,1);
        auto d=__half22float2(*(const half2*)b);ws[g*gridDim.x+r]=make_float2(sc*d.x,-mn*d.y);
    }
    // Each group of 8 is permuted 0,4,1,5,... identically in W and X.
    int a=l%4, lane=r%8*4+a,seg=l/8;
    auto src=b+16+seg*32+a*8;unsigned packed=0;
    #pragma unroll
    for(int j=0;j<4;j++) packed|=(((src[j]>>((l/4%2)*4))&15)|(((src[j+4]>>((l/4%2)*4))&15)<<4))<<(8*j);
    ((unsigned*)(w+(((r/16)*groups+g)*4+seg)*32+lane))[2*(l/4%2)+(r/8%2)]=packed;
}
// mode 0: W4A4, 1: W4A8 using two INT8 MMAs per K64, 2: exact W4A8 using two INT4 MMAs.
template<int mode> __global__ void packx(const float* x,unsigned *out,float2 *xs,int groups){
    int n=blockIdx.x,g=blockIdx.y,l=threadIdx.x;const float *v=x+(n*groups+g)*256+l*8;
    float a[8],mx=0;
    #pragma unroll
    for(int j=0;j<8;j++){a[j]=v[j];mx=fmaxf(mx,fabsf(a[j]));}
    for(int j=16;j;j>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,j));
    float step=mx/(mode==0?7.f:127.f), inv=mx==0?0:1.f/step;
    unsigned lo=0,hi=0;int sum=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        int q=__float2int_rn(a[j]*inv);sum+=q;int shift=8*(j%4)+4*(j/4);
        if constexpr(mode==1){ if(j<4)lo|=(q&255u)<<(8*j);else hi|=(q&255u)<<(8*(j-4)); }
        else {lo|=(q&15u)<<shift;hi|=((q>>4)&15u)<<shift;}
    }
    for(int j=16;j;j>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,j);
    if(!l)xs[g*gridDim.x+n]=make_float2(step,sum*step);
    int i=(((n/8*groups+g)*4+l/8)*32+(n%8)*4+l%4),j=l/4%2;
    if constexpr(mode==0)out[i*2+j]=lo;
    else {out[i*4+j]=lo;out[i*4+j+2]=hi;}
}
#define MMA(op,c,x,y,z,t,u,v) asm volatile("mma.sync.aligned." op " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(x),"r"(y),"r"(z),"r"(t),"r"(u),"r"(v))
template<int mode,int I,int J,bool gate=false> __global__ void mat(const uint4* __restrict__ w,const float2* __restrict__ ws,const unsigned* __restrict__ x,const float2* __restrict__ xs,float* __restrict__ y,int M,int N,int groups){
    int l=threadIdx.x%32,m0=blockIdx.x*I,n0=(blockIdx.y*(blockDim.x/32)+threadIdx.x/32)*J;
    if(n0*8>=N)return;
    float acc[I][J][4]={};
    for(int g=0;g<groups;g++){
        int d[I][J][4]={};
        #pragma unroll
        for(int k=0;k<4;k++){
            uint4 b[J];
            #pragma unroll
            for(int j=0;j<J;j++){
                int idx=(((n0+j)*groups+g)*4+k)*32+l;
                if constexpr(mode==0){auto v=((const uint2*)x)[idx];b[j].x=v.x;b[j].y=v.y;}
                else b[j]=((const uint4*)x)[idx];
            }
            #pragma unroll
            for(int i=0;i<I;i++){
                auto a=w[(((m0+i)*groups+g)*4+k)*32+l];
                #pragma unroll
                for(int j=0;j<J;j++){
                    auto &c=d[i][j];auto p=b[j];
                    if constexpr(mode==0){MMA("m16n8k64.row.col.s32.u4.s4.s32",c,a.x,a.y,a.z,a.w,p.x,p.y);}
                    if constexpr(mode==1){
                        unsigned mask=0x0f0f0f0f;
                        MMA("m16n8k32.row.col.s32.s8.s8.s32",c,a.x&mask,a.y&mask,a.x>>4&mask,a.y>>4&mask,p.x,p.z);
                        MMA("m16n8k32.row.col.s32.s8.s8.s32",c,a.z&mask,a.w&mask,a.z>>4&mask,a.w>>4&mask,p.y,p.w);
                    }
                    if constexpr(mode==2){
                        int h[4]={};MMA("m16n8k64.row.col.s32.u4.s4.s32",h,a.x,a.y,a.z,a.w,p.z,p.w);
                        MMA("m16n8k64.row.col.s32.u4.u4.s32",c,a.x,a.y,a.z,a.w,p.x,p.y);
                        #pragma unroll
                        for(int u=0;u<4;u++)c[u]+=16*h[u];
                    }
                }
            }
        }
        #pragma unroll
        for(int i=0;i<I;i++){
            #pragma unroll
            for(int j=0;j<J;j++){
                #pragma unroll
                for(int u=0;u<4;u++){
                    int m=(m0+i)*16+l/4+8*(u/2),n=(n0+j)*8+2*(l%4)+u%2;
                    auto s=ws[g*M+m],t=xs[g*N+n];
                    acc[i][j][u]+=s.x*t.x*d[i][j][u]+s.y*t.y;
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<I;i++){
        #pragma unroll
        for(int j=0;j<J;j++){
            #pragma unroll
            for(int u=0;u<4;u++){
                int m=(m0+i)*16+l/4+8*(u/2),n=(n0+j)*8+2*(l%4)+u%2;float v=acc[i][j][u];
                if constexpr(gate) v=(v/(1.f+expf(-v)))*y[n*M+m];
                y[n*M+m]=v;
            }
        }
    }
}
#undef MMA
}
