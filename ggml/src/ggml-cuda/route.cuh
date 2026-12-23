#pragma once
#include "mmid.cuh"
#include <cuda_bf16.h>
namespace routed {
// Blockwise symmetric signed activation quantization, one group of 32 per four lanes.
// Reorder to [expert tile][group][token][4 words] with each byte matching a Q4_1 byte.
template<int J,typename T> __global__ void pack(const T *x, unsigned *b,float2 *sc, const int *src,const ggml_cuda_mm_id_tile_spec *tiles,int G){
    auto tile=tiles[blockIdx.y];if(tile.col_low>=tile.col_high)return;
    const int l=threadIdx.x%32,g=blockIdx.x*4+threadIdx.x/32,n=threadIdx.y*8+l/4,c=tile.col_low+n;
    const int idx=(blockIdx.y*G+g)*(J*8)+n;
    if(c>=tile.col_high){b[idx*4+l%4]=0;if(!(l%4))sc[idx]=make_float2(0,0);return;}
    const T* p=x+(src[c]*G+g)*32+(l%4)*4;
    float a[8],mx=0;
    #pragma unroll
    for(int i=0;i<8;i++){a[i]=float(p[i/2+16*(i%2)]);mx=fmaxf(mx,fabsf(a[i]));}
    unsigned mask=0xfu<<(l&28);
    for(int j=1;j<=2;j*=2)mx=fmaxf(mx,__shfl_xor_sync(mask,mx,j));
    float d=__fdiv_rn(mx,7.f),inv=d?__fdiv_rn(1.f,d):0;int sum=0;unsigned v=0;
    #pragma unroll
    for(int i=0;i<8;i++){int q=__float2int_rn(__fmul_rn(a[i],inv));v|=(q&15u)<<(4*i);sum+=q;}
    for(int j=1;j<=2;j*=2)sum+=__shfl_xor_sync(mask,sum,j);
    b[idx*4+l%4]=v;if(!(l%4))sc[idx]=make_float2(d,d*sum);
}
template<int I,int J,typename T> __global__ void moe(const unsigned* __restrict__ raw,const unsigned* __restrict__ b,const float2* __restrict__ sc,T* __restrict__ out,const int* dst,const ggml_cuda_mm_id_tile_spec *tiles,int G,int M){
    auto tile=tiles[blockIdx.y];if(tile.col_low>=tile.col_high)return;
    int l=threadIdx.x%32,m0=(blockIdx.x*4+threadIdx.x/32)*I*16;
    raw+=(tile.expert*M+m0+l/4)*G*5;
    float acc[I][J][4]={};
    #pragma unroll 3
    for(int g=0;g<G;g++){
        auto idx=(blockIdx.y*G+g)*J*8;
        #pragma unroll
        for(int i=0;i<I;i++){
            auto r=raw+(i*16*G+g)*5;unsigned a0=r[1+l%4],a1=r[8*G*5+1+l%4];
            float2 h[2]={__half22float2(*(const half2*)r),__half22float2(*(const half2*)(r+8*G*5))};
            #pragma unroll
            for(int j=0;j<J;j++){
                unsigned v=b[(idx+8*j)*4+l];int d[4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(a0),"r"(a1),"r"(v),"r"(0));
                #pragma unroll
                for(int z=0;z<4;z++){
                    auto s=h[z/2],t=sc[idx+8*j+2*(l%4)+z%2];acc[i][j][z]+=s.x*t.x*d[z]+s.y*t.y;
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<I;i++)for(int j=0;j<J;j++)for(int z=0;z<4;z++){
        int c=tile.col_low+j*8+2*(l%4)+z%2;
        if(c<tile.col_high)out[dst[c]*M+m0+i*16+l/4+8*(z/2)]=T(acc[i][j][z]);
    }
}
template<int I,int J> static void launch(ggml_backend_cuda_context &ctx,const ggml_tensor *a,const ggml_tensor *b,const ggml_tensor *ids,ggml_tensor *o){
    int M=a->ne[1],G=a->ne[0]/32,E=a->ne[2],T=ids->ne[1],U=ids->ne[0],R=T*U;
    auto st=ctx.stream();int tiles=ggml_cuda_mm_ids_n_tiles(E,R,J*8);
    ggml_cuda_pool_alloc<int> src(ctx.pool(),R),dst(ctx.pool(),R+J*8);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> spec(ctx.pool(),tiles);
    ggml_cuda_pool_alloc<unsigned> packbuf(ctx.pool(),tiles*J*8*G*4);ggml_cuda_pool_alloc<float2> scales(ctx.pool(),tiles*J*8*G);
    ggml_cuda_launch_mm_ids_helper((const int*)ids->data,src.get(),dst.get(),spec.get(),E,T,U,b->ne[1],J*8,ids->nb[1]/4,b->ne[1],false,o->data,M,M,U*M,o->type,st);
#define PACKIN(dtype) pack<J><<<dim3(G/4,tiles),dim3(128,J),0,st>>>((const dtype*)b->data,packbuf.get(),scales.get(),src.get(),spec.get(),G)
#define MOEOUT(dtype) moe<I,J><<<dim3(M/(64*I),tiles),128,0,st>>>((const unsigned*)a->data,packbuf.get(),scales.get(),(dtype*)o->data,dst.get(),spec.get(),G,M)
    if(b->type==GGML_TYPE_F32){PACKIN(float);}else{PACKIN(__nv_bfloat16);}
    if(o->type==GGML_TYPE_F32){MOEOUT(float);}else{MOEOUT(__nv_bfloat16);}
#undef PACKIN
#undef MOEOUT
    CUDA_CHECK(cudaGetLastError());
}
static bool run(ggml_backend_cuda_context &ctx,ggml_tensor *o){
    auto a=o->src[0],b=o->src[1],ids=o->src[2];static const char *mode=getenv("INK_TEST");
    if(!mode||a->type!=GGML_TYPE_Q4_1||ids->type!=GGML_TYPE_I32||ids->ne[1]<64||ids->ne[1]>2048||ids->ne[0]>32||ids->ne[2]!=1||ids->ne[3]!=1||ids->nb[0]!=4||a->ne[3]!=1||b->ne[3]!=1||o->ne[3]!=1||a->ne[2]!=128||a->ne[1]!=2304||(a->ne[0]!=1152&&a->ne[0]!=2304)||!ggml_is_contiguous(a)||!ggml_is_contiguous(b)||!ggml_is_contiguous(o)||a->ne[0]!=b->ne[0]||o->ne[0]!=2304||o->ne[1]!=ids->ne[0]||o->ne[2]!=ids->ne[1]||b->ne[2]!=ids->ne[1]||(b->ne[1]!=1&&b->ne[1]!=ids->ne[0])||(b->type!=GGML_TYPE_F32&&b->type!=GGML_TYPE_BF16)||(o->type!=GGML_TYPE_F32&&o->type!=GGML_TYPE_BF16))return false;
    static bool seen[2]={};int i=a->ne[0]==1152;if(!seen[i]){seen[i]=true;fprintf(stderr,"Inkling test backend: mode=%s K=%d tokens=%d topk=%d input=%s out=%s\n",mode,int(a->ne[0]),int(ids->ne[1]),int(ids->ne[0]),ggml_type_name(b->type),ggml_type_name(o->type));}
    if(*mode=='1')launch<2,2>(ctx,a,b,ids,o);else if(*mode=='2')launch<2,4>(ctx,a,b,ids,o);else launch<1,4>(ctx,a,b,ids,o);
    return true;
}
}
