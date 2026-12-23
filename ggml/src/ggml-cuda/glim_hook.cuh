#include "glim.cuh"
// Experimental backend; only for the verified Meta 1.5 30B Q4_K file, single GPU.
namespace glim {
__device__ __forceinline__ uint2 pairpack(uint2 a){
    unsigned mask=0x0f0f0f0fu;
    return make_uint2((a.x&mask)|((a.y&mask)<<4),((a.x>>4)&mask)|(a.y&~mask));
}
__global__ void stage(const unsigned char *raw,uint4 *w,float2 *ws,int G,int M){
    const int g=blockIdx.y,l=threadIdx.x%32,k=threadIdx.x/32,r=blockIdx.x*16+l/4;
    const unsigned char *p=raw+(r*G+g)*144;
    auto a=pairpack(*(const uint2*)(p+16+k*32+l%4*8));
    auto b=pairpack(*(const uint2*)(p+8*G*144+16+k*32+l%4*8));
    w[((blockIdx.x*G+g)*4+k)*32+l]=make_uint4(a.x,b.x,a.y,b.y);
    if(threadIdx.x<16){
        int i=blockIdx.x*16+threadIdx.x;
        auto q=raw+(i*G+g)*144; auto d=__half22float2(*(const half2*)q);
        const int sc=q[4]&63,mn=q[8]&63;
        #pragma unroll
        for(int j=0;j<4;j++) if((q[4+j]&63)!=sc || (q[8+j]&63)!=mn || ((q[12+j]&15)|((q[4+j]>>6)<<4))!=sc || ((q[12+j]>>4)|((q[8+j]>>6)<<4))!=mn) asm volatile("trap;");
        ws[g*M+i]=make_float2(sc*d.x,-mn*d.y);
    }
}
static int mode_id(){static const int id=[](){const char *e=getenv("GLIM_TEST");return e && strlen(e)==1 && e[0]>='0' && e[0]<='2'?int(e[0]-'0'):-1;}();return id;}
// Experiment only: single model, process lifetime, immutable GPU weights. Do not enable on a reloadable server.
struct slot {const void *src; uint4 *p; float2 *s; cudaStream_t stream;};
static slot* shadow(const ggml_tensor* a,int M,int G,cudaStream_t st,bool &hit){
    static thread_local slot slots[400]={};static thread_local int count=0;static thread_local size_t used=0;
    static const int limit=getenv("GLIM_CACHE_MB")?atoi(getenv("GLIM_CACHE_MB")):0;
    if(limit<=0||limit>6000||!strstr(a->name,"blk.")||!strstr(a->name,".weight"))return nullptr;
    for(int i=0;i<count;i++)if(slots[i].src==a->data&&slots[i].stream==st){
        static thread_local bool logged=false;if(!logged){fprintf(stderr,"Glimmer cache hits: %d tensors, %zu MiB\n",count,used>>20);logged=true;}
        hit=true;return &slots[i];}
    size_t bytes=136ull*M*G;
    if(count>=400||used+bytes>size_t(limit)*1048576)return nullptr;
    cudaStreamCaptureStatus status;CUDA_CHECK(cudaStreamIsCapturing(st,&status));if(status!=cudaStreamCaptureStatusNone)return nullptr;
    size_t avail,total;CUDA_CHECK(cudaMemGetInfo(&avail,&total));if(avail<bytes+1024ull*1024*1024)return nullptr;
    uint4 *ptr=nullptr;CUDA_CHECK(cudaMalloc(&ptr,bytes));slots[count]={a->data,ptr,(float2*)(ptr+M*G*8),st};used+=bytes;return &slots[count++];
}
static bool try_gemm(ggml_backend_cuda_context &ctx,const ggml_tensor *a,const ggml_tensor *b,ggml_tensor *o,const ggml_tensor *gate=nullptr){
    int id=mode_id(); if(id<0 || a->type!=GGML_TYPE_Q4_K || b->type!=GGML_TYPE_F32 || o->type!=GGML_TYPE_F32 || !ggml_is_contiguous(a)||!ggml_is_contiguous(b)||!ggml_is_contiguous(o) || !ggml_is_matrix(a)||!ggml_is_matrix(b)||!ggml_is_matrix(o))return false;
    int M=a->ne[1],K=a->ne[0],N=b->ne[1],G=K/256;
    if(M%64 || K%256 || N<128 || N%64 || N>2048 || !((K==6656&&(M==4096||M==19968)) || (M==6656&&(K==4096||K==19968))))return false;
    static bool first=true;if(first){fprintf(stderr,"Glimmer test backend: mode=%d M=%d K=%d N=%d\n",id,M,K,N);first=false;}
    ggml_cuda_pool_alloc<uint4> w(ctx.pool(),M*K/32);
    ggml_cuda_pool_alloc<float2> ws(ctx.pool(),M*G);
    ggml_cuda_pool_alloc<unsigned> x(ctx.pool(),K*N/4);
    ggml_cuda_pool_alloc<float2> xs(ctx.pool(),N*G);
    auto st=ctx.stream();
    for(int step=0;step<(gate?2:1);step++){
    auto src=step?gate:a;bool hit=false;auto cached=shadow(src,M,G,st,hit);
    uint4 *wp=cached?cached->p:w.get();float2 *sp=cached?cached->s:ws.get();
    if(!hit)stage<<<dim3(M/16,G),128,0,st>>>((const unsigned char*)src->data,wp,sp,G,M);
#define DOT(D,J,H) mat<D,4,J,H><<<dim3(M/64,(N+J*32-1)/(J*32)),128,0,st>>>(wp,sp,x.get(),xs.get(),(float*)o->data,M,N,G);
#define APPLY(D,J) if(!step){packx<D><<<dim3(N,G),32,0,st>>>((float*)b->data,x.get(),xs.get(),G); DOT(D,J,false)}else{DOT(D,J,true)}
    if(id==0){APPLY(0,2)}else if(id==1){APPLY(1,4)}else{APPLY(2,2)}
#undef APPLY
#undef DOT
    }
    CUDA_CHECK(cudaGetLastError());return true;
}
}
bool test_glim_fuse(ggml_backend_cuda_context &ctx,const ggml_tensor *up,const ggml_tensor *gate,ggml_tensor *glu){
    if(!getenv("GLIM_FUSE")||up->op!=GGML_OP_MUL_MAT||gate->op!=GGML_OP_MUL_MAT||up->src[1]!=gate->src[1]||ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU||ggml_get_src_scale(up,0)||ggml_get_src_scale(gate,0)||!ggml_are_same_shape(up->src[0],gate->src[0])||gate->src[0]->type!=GGML_TYPE_Q4_K||!ggml_is_contiguous(gate->src[0])||!ggml_are_same_shape(up,glu)||glu->data==up->src[1]->data)return false;
    if(!glim::try_gemm(ctx,up->src[0],up->src[1],glu,gate->src[0]))return false;
    static bool logged=false;if(!logged){fprintf(stderr,"Glimmer fused SwiGLU active\n");logged=true;}return true;
}
