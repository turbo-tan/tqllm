#include "gdn.hpp"
#include "contig_rc.hpp"
#include "debug.hpp"
#include "kernel_rows.hpp"
#include "shape_constants.hpp"
#include "threadgroup_fit.hpp"
#include <array>
#include <cmath>
#include <optional>
#include <vector>
#include <mlx/compile.h>
#include <stdexcept>
#include <cstdlib>
#include <string_view>
#include <limits>
#include <string>

namespace tqllm::mlx_backend {
namespace mx=mlx::core;
namespace {
mx::array bf(const mx::array& x) {return mx::astype(mx::astype(x,mx::bfloat16),mx::float32);}
std::vector<mx::array> convolve(const std::vector<mx::array>& args) {
    const auto& joined=args[0];const auto& weights=args[1];
    const int m=joined.shape(0)-3,width=joined.shape(1);
    auto result=mx::zeros({m,width});
    for(int tap=0;tap<4;++tap) {
        auto w=mx::reshape(mx::slice(weights,{0,tap},{width,tap+1}),{1,width});
        result=mx::add(result,mx::multiply(mx::slice(joined,{tap,0},{tap+m,width}),w));
    }
    result=bf(result);
    return {bf(mx::multiply(result,mx::sigmoid(result)))};
}
std::vector<mx::array> normalize(const std::vector<mx::array>& args) {
    auto inverse=mx::rsqrt(mx::add(mx::sum(mx::square(args[0]),-1,true),mx::array(1e-6f)));
    return {mx::multiply(args[0],mx::multiply(inverse,args[1]))};
}
std::vector<mx::array> decay(const std::vector<mx::array>& args) {
    auto dt=mx::add(args[0],args[1]);
    auto sp=mx::add(mx::maximum(dt,mx::array(0.0f)),mx::log1p(mx::exp(mx::negative(mx::abs(dt)))));
    return {mx::exp(mx::multiply(sp,args[2]))};
}
}
mx::array gdn_convolve(const mx::array& joined,const mx::array& weights,bool compiled) {
    if(joined.ndim()!=2 || joined.shape(0)<4 || weights.shape()!=mx::Shape{joined.shape(1),4} ||
       joined.dtype()!=mx::float32 || weights.dtype()!=mx::float32)
        throw std::invalid_argument("invalid GDN convolution dimensions");
    static auto fused=mx::compile(convolve);
    return compiled?fused({joined,weights})[0]:convolve({joined,weights})[0];
}
mx::array gdn_convolve_native(const mx::array& joined,const mx::array& weights) {
    if(joined.ndim()!=2 || joined.shape(0)<4 || joined.shape(1)<1 ||
       uint64_t(joined.shape(0)-3)*uint64_t(joined.shape(1))>uint64_t(std::numeric_limits<int>::max()) ||
       weights.shape()!=mx::Shape{joined.shape(1),4} ||
       joined.dtype()!=mx::float32 || weights.dtype()!=mx::float32)
        throw std::invalid_argument("invalid native GDN convolution dimensions");
    const int m=joined.shape(0)-3,width=joined.shape(1);
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_convolve_native",{"TQ_ROWS", "joined","weights"},{"out"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    const int M = TQ_ROWS[0];
uint i=thread_position_in_grid.x;
if(i>=M*WIDTH)return;
uint token=i/WIDTH,col=i%WIDTH;
float sum=0.0f;
for(uint tap=0;tap<4u;++tap)sum=sum+joined[(token+tap)*WIDTH+col]*weights[col*4u+tap];
float rounded=float(bfloat16_t(sum));
float gate=1.0f/(1.0f+exp(-rounded));
out[i]=float(bfloat16_t(rounded*gate));
)METAL");
    return kernel({kernel_rows(m), tqllm::mlx_backend::contig_rc(joined),tqllm::mlx_backend::contig_rc(weights)},{{m,width}},{mx::float32},
        {m*width,1,1},{256,1,1},{{"WIDTH",width}},std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}
std::pair<mx::array,mx::array> gdn_gates_native(const mx::array& alpha,const mx::array& beta,
    const mx::array& bias,const mx::array& rate) {
    const int a_mode=alpha.dtype()==mx::float16?1:(alpha.dtype()==mx::bfloat16?2:0);
    const int b_mode=beta.dtype()==mx::float16?1:(beta.dtype()==mx::bfloat16?2:0);
    if(alpha.ndim()!=2 || alpha.shape(0)<1 || alpha.shape(1)<1 ||
       alpha.size()>size_t(std::numeric_limits<int>::max()) ||
       alpha.shape()!=beta.shape() || bias.shape()!=mx::Shape{alpha.shape(1)} ||
       rate.shape()!=bias.shape() ||
       (a_mode==0 && alpha.dtype()!=mx::float32) || (b_mode==0 && beta.dtype()!=mx::float32) ||
       bias.dtype()!=mx::float32 || rate.dtype()!=mx::float32)
        throw std::invalid_argument("invalid native GDN gates dimensions");
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_gates_native",{"TQ_ROWS","alpha","beta","bias","rate"},
        {"decay","gate"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
const uint N=uint(TQ_ROWS[0]);
uint i=thread_position_in_grid.x;
if(i>=N)return;
uint head=i%HEADS;
const float av=A_MODE==1?float(((const device half*)alpha)[i]):(A_MODE==2?float(((const device bfloat*)alpha)[i]):((const device float*)alpha)[i]);
const float bv=B_MODE==1?float(((const device half*)beta)[i]):(B_MODE==2?float(((const device bfloat*)beta)[i]):((const device float*)beta)[i]);
float dt=av+bias[head];
float softplus=max(dt,0.0f)+log1p(exp(-abs(dt)));
decay[i]=exp(softplus*rate[head]);
gate[i]=1.0f/(1.0f+exp(-bv));
)METAL");
    auto result=kernel({kernel_rows(int(alpha.size())),tqllm::mlx_backend::contig_rc(alpha),tqllm::mlx_backend::contig_rc(beta),tqllm::mlx_backend::contig_rc(bias),tqllm::mlx_backend::contig_rc(rate)},
        {alpha.shape(),alpha.shape()},{mx::float32,mx::float32},{int(alpha.size()),1,1},{256,1,1},
        {{"HEADS",alpha.shape(1)},{"A_MODE",a_mode},{"B_MODE",b_mode}},std::nullopt,false,mx::Device(mx::Device::gpu));
    return {result[0],result[1]};
}
// conv + silu (as gdn_convolve_native) and the q / k normalization in one launch: one simdgroup per (token, 128-column
// segment); segments [0, KH) are q (scaled by qscale), [KH, 2KH) are k, the rest v (no normalization).
mx::array gdn_pre_fused(const mx::array& joined,const mx::array& weights,int kh,float qscale) {
    if(joined.ndim()!=2 || joined.shape(0)<4 || weights.shape()!=mx::Shape{joined.shape(1),4} || joined.shape(1)%128 ||
       joined.dtype()!=mx::float32 || weights.dtype()!=mx::float32)
        throw std::invalid_argument("invalid fused GDN prep dimensions");
    const int m=joined.shape(0)-3,width=joined.shape(1),segs=width/128;
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_pre_fused",{"joined","weights","qscale"},{"out"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint lane=thread_index_in_simdgroup;
uint seg=threadgroup_position_in_grid.x*4u+simdgroup_index_in_threadgroup;
uint token=threadgroup_position_in_grid.y;
if(seg>=uint(SEGS))return;
float x[4];
for(uint e=0;e<4u;++e) {
    uint col=seg*128u+lane*4u+e;
    float sum=0.0f;
    for(uint tap=0;tap<4u;++tap)sum=sum+joined[(token+tap)*WIDTH+col]*weights[col*4u+tap];
    float rounded=float(bfloat16_t(sum));
    float gate=1.0f/(1.0f+exp(-rounded));
    x[e]=float(bfloat16_t(rounded*gate));
}
if(seg<2u*uint(KH)) {
    float ss=0.0f;
    for(uint e=0;e<4u;++e)ss+=x[e]*x[e];
    ss=simd_sum(ss);
    float factor=rsqrt(ss+1e-6f)*(seg<uint(KH)?qscale:1.0f);
    for(uint e=0;e<4u;++e)x[e]=x[e]*factor;
}
for(uint e=0;e<4u;++e)out[token*WIDTH+seg*128u+lane*4u+e]=x[e];
)METAL");
    return kernel({tqllm::mlx_backend::contig_rc(joined),tqllm::mlx_backend::contig_rc(weights),mx::array(qscale)},{{m,width}},{mx::float32},
        {((segs+3)/4)*128,m,1},{128,1,1},{{"WIDTH",width},{"SEGS",segs},{"KH",kh}},
        std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}
// gdn_pre_fused on a prefill pack's FP16 product (qkv in its first WIDTH columns, row stride LD), the conv history
// separate: each joined value is history row r < 3 or the product's BF16 rounding (as round_product), read in place, so
// no rounded copy, no concatenate; q, k and v come out as separate dense arrays (the scan reads them without copies).
// Bitwise equal to gdn_pre_fused(concatenate(history, round(product))).
std::array<mx::array,3> gdn_pre_pack(const mx::array& history,const mx::array& product,int width,const mx::array& weights,
                                     int kh,float qscale) {
    const int m=product.shape(0),ld=product.shape(1),segs=width/128;
    const bool is_bf16=product.dtype()==mx::bfloat16;
    if(product.ndim()!=2 || (product.dtype()!=mx::float16 && !is_bf16) || ld<width || width%128 || history.shape()!=mx::Shape{3,width} ||
       history.dtype()!=mx::float32 || weights.shape()!=mx::Shape{width,4} || weights.dtype()!=mx::float32 || 2*kh*128>=width)
        throw std::invalid_argument("invalid packed GDN prep dimensions");
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_pre_pack",{"hist","prod","weights","qscale"},{"q","k","v"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint lane=thread_index_in_simdgroup;
uint seg=threadgroup_position_in_grid.x*4u+simdgroup_index_in_threadgroup;
uint token=threadgroup_position_in_grid.y;
if(seg>=uint(SEGS))return;
const uint base_col=seg*128u+lane*4u;
const float4 w0=*(const device float4*)(weights+(base_col+0u)*4u);
const float4 w1=*(const device float4*)(weights+(base_col+1u)*4u);
const float4 w2=*(const device float4*)(weights+(base_col+2u)*4u);
const float4 w3=*(const device float4*)(weights+(base_col+3u)*4u);
float4 sum=float4(0.0f);
for(uint tap=0;tap<4u;++tap) {
    uint r=token+tap;
    float4 j;
    if(r<3u) {
        j=*(const device float4*)(hist+r*WIDTH+base_col);
    } else {
        const size_t po=(size_t)(r-3u)*LD+base_col;
        if(IS_BF16) {
            const ushort4 u=*(const device ushort4*)((const device ushort*)prod+po);
            j=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),
                     as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
        } else {
            const half4 h=*(const device half4*)((const device half*)prod+po);
            j=float4(float(bfloat16_t(float(h.x))),float(bfloat16_t(float(h.y))),
                     float(bfloat16_t(float(h.z))),float(bfloat16_t(float(h.w))));
        }
    }
    sum=sum+j*float4(w0[tap],w1[tap],w2[tap],w3[tap]);
}
float4 x;
for(uint e=0;e<4u;++e) {
    float rounded=float(bfloat16_t(sum[e]));
    float gate=1.0f/(1.0f+exp(-rounded));
    x[e]=float(bfloat16_t(rounded*gate));
}
if(seg<2u*uint(KH)) {
    float ss=simd_sum(dot(x,x));
    x=x*(rsqrt(ss+1e-6f)*(seg<uint(KH)?qscale:1.0f));
}
constexpr uint QW=uint(KH)*128u,VW=uint(WIDTH)-2u*QW;
if(base_col<QW) *(device float4*)(q+token*QW+base_col)=x;
else if(base_col<2u*QW) *(device float4*)(k+token*QW+base_col-QW)=x;
else *(device float4*)(v+token*VW+base_col-2u*QW)=x;
)METAL");
    auto out=kernel({tqllm::mlx_backend::contig_rc(history),tqllm::mlx_backend::contig_rc(product),tqllm::mlx_backend::contig_rc(weights),mx::array(qscale)},
        {{m,kh*128},{m,kh*128},{m,width-2*kh*128}},{mx::float32,mx::float32,mx::float32},
        {((segs+3)/4)*128,m,1},{128,1,1},{{"WIDTH",width},{"SEGS",segs},{"KH",kh},{"LD",ld},{"IS_BF16",int(is_bf16)}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    return {out[0],out[1],out[2]};
}
GdnPrePack gdn_pre_pack_with_history(const mx::array& history,const mx::array& product,int width,const mx::array& weights,
                                     int kh,float qscale,bool qk_bf16,bool v_bf16) {
    const int m=product.ndim()==2?product.shape(0):0,ld=product.ndim()==2?product.shape(1):0,segs=width/128;
    const bool is_bf16=product.dtype()==mx::bfloat16;
    if(product.ndim()!=2 || m<1 || (product.dtype()!=mx::float16 && !is_bf16) || ld<width || width%128 ||
       history.shape()!=mx::Shape{3,width} || history.dtype()!=mx::float32 ||
       weights.shape()!=mx::Shape{width,4} || weights.dtype()!=mx::float32 || 2*kh*128>=width)
        throw std::invalid_argument("invalid packed GDN prep dimensions");
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_pre_pack_hist",{"TQ_ROWS","hist","prod","weights","qscale"},{"q","k","v","next_hist"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
const uint M=uint(TQ_ROWS[0]);
uint lane=thread_index_in_simdgroup;
uint seg=threadgroup_position_in_grid.x*4u+simdgroup_index_in_threadgroup;
uint token=threadgroup_position_in_grid.y;
if(seg>=uint(SEGS))return;
const uint base_col=seg*128u+lane*4u;
const float4 w0=*(const device float4*)(weights+(base_col+0u)*4u);
const float4 w1=*(const device float4*)(weights+(base_col+1u)*4u);
const float4 w2=*(const device float4*)(weights+(base_col+2u)*4u);
const float4 w3=*(const device float4*)(weights+(base_col+3u)*4u);
float4 sum=float4(0.0f);
for(uint tap=0;tap<4u;++tap) {
    uint r=token+tap;
    float4 j;
    if(r<3u) {
        j=*(const device float4*)(hist+r*uint(WIDTH)+base_col);
    } else {
        const size_t po=(size_t)(r-3u)*uint(LD)+base_col;
        if(IS_BF16) {
            const ushort4 u=*(const device ushort4*)((const device ushort*)prod+po);
            j=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),
                     as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
        } else {
            const half4 h=*(const device half4*)((const device half*)prod+po);
            j=float4(float(bfloat16_t(float(h.x))),float(bfloat16_t(float(h.y))),
                     float(bfloat16_t(float(h.z))),float(bfloat16_t(float(h.w))));
        }
    }
    sum=sum+j*float4(w0[tap],w1[tap],w2[tap],w3[tap]);
}
float4 x;
for(uint e=0;e<4u;++e) {
    float rounded=float(bfloat16_t(sum[e]));
    float gate=1.0f/(1.0f+exp(-rounded));
    x[e]=float(bfloat16_t(rounded*gate));
}
if(seg<2u*uint(KH)) {
    float ss=simd_sum(dot(x,x));
    x=x*(rsqrt(ss+1e-6f)*(seg<uint(KH)?qscale:1.0f));
}
constexpr uint QW=uint(KH)*128u,VW=uint(WIDTH)-2u*QW;
if(base_col<QW) {
    const size_t qo=(size_t)token*QW+base_col;
    if(QK_BF16) {
        const ushort4 u(as_type<ushort>(bfloat16_t(x.x)),as_type<ushort>(bfloat16_t(x.y)),
                        as_type<ushort>(bfloat16_t(x.z)),as_type<ushort>(bfloat16_t(x.w)));
        *(device ushort4*)((device ushort*)q+qo)=u;
    } else {
        *(device float4*)((device float*)q+qo)=x;
    }
} else if(base_col<2u*QW) {
    const size_t ko=(size_t)token*QW+base_col-QW;
    if(QK_BF16) {
        const ushort4 u(as_type<ushort>(bfloat16_t(x.x)),as_type<ushort>(bfloat16_t(x.y)),
                        as_type<ushort>(bfloat16_t(x.z)),as_type<ushort>(bfloat16_t(x.w)));
        *(device ushort4*)((device ushort*)k+ko)=u;
    } else {
        *(device float4*)((device float*)k+ko)=x;
    }
} else {
    const size_t vo=(size_t)token*VW+base_col-2u*QW;
    if(V_BF16) {
        const ushort4 u(as_type<ushort>(bfloat16_t(x.x)),as_type<ushort>(bfloat16_t(x.y)),
                        as_type<ushort>(bfloat16_t(x.z)),as_type<ushort>(bfloat16_t(x.w)));
        *(device ushort4*)((device ushort*)v+vo)=u;
    } else {
        *(device float4*)((device float*)v+vo)=x;
    }
}
if(M>=3u) {
    if(token>=M-3u) {
        const uint hr=token-(M-3u);
        const size_t po=(size_t)token*uint(LD)+base_col;
        float4 hv;
        if(IS_BF16) {
            const ushort4 u=*(const device ushort4*)((const device ushort*)prod+po);
            hv=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),
                      as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
        } else {
            // exact f16->f32 history per gdn_pre_pack_with_history contract
            hv=float4(*(const device half4*)((const device half*)prod+po));
        }
        *(device float4*)(next_hist+hr*uint(WIDTH)+base_col)=hv;
    }
} else if(token==0u) {
    for(uint hr=0u;hr<3u;++hr) {
        const uint r=M+hr;
        float4 hv;
        if(r<3u) {
            hv=*(const device float4*)(hist+r*uint(WIDTH)+base_col);
        } else {
            const size_t po=(size_t)(r-3u)*uint(LD)+base_col;
            if(IS_BF16) {
                const ushort4 u=*(const device ushort4*)((const device ushort*)prod+po);
                hv=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),
                          as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
            } else {
                // exact f16->f32 history per gdn_pre_pack_with_history contract
                hv=float4(*(const device half4*)((const device half*)prod+po));
            }
        }
        *(device float4*)(next_hist+hr*uint(WIDTH)+base_col)=hv;
    }
}
)METAL");
    const mx::Dtype qk_dt=qk_bf16?mx::bfloat16:mx::float32,v_dt=v_bf16?mx::bfloat16:mx::float32;
    auto out=kernel({kernel_rows(m),tqllm::mlx_backend::contig_rc(history),tqllm::mlx_backend::contig_rc(product),tqllm::mlx_backend::contig_rc(weights),mx::array(qscale)},
        {{m,kh*128},{m,kh*128},{m,width-2*kh*128},{3,width}},{qk_dt,qk_dt,v_dt,mx::float32},
        {((segs+3)/4)*128,m,1},{128,1,1},
        {{"WIDTH",width},{"SEGS",segs},{"KH",kh},{"LD",ld},{"IS_BF16",int(is_bf16)},
         {"QK_BF16",int(qk_bf16)},{"V_BF16",int(v_bf16)}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    return {out[0],out[1],out[2],out[3]};
}
// gdn_post_fused with z read in place from a prefill pack's FP16 product (columns offset .. offset + heads x 128, row
// stride LD) and rounded as round_product: bitwise equal to gdn_post_fused(y, reshape(round(product slice)))
mx::array gdn_post_pack(const mx::array& y,const mx::array& product,int offset,const mx::array& weight,float eps,bool sigmoid_gate,int out_mode) {
    const bool is_bf16=product.dtype()==mx::bfloat16;
    const bool y_bf16=y.dtype()==mx::bfloat16;
    if(y.ndim()!=4 || y.shape(3)!=128 || (y.dtype()!=mx::float32 && !y_bf16) || product.ndim()!=2 || (product.dtype()!=mx::float16 && !is_bf16) ||
       product.shape(0)!=y.shape(1) || offset+y.shape(2)*128>product.shape(1) || weight.shape()!=mx::Shape{128} ||
       weight.dtype()!=mx::float32 || out_mode<0 || out_mode>2)
        throw std::invalid_argument("invalid packed GDN output dimensions");
    const int rows=y.shape(1)*y.shape(2);
    const mx::Dtype out_dt=out_mode==1?mx::bfloat16:(out_mode==2?mx::float16:mx::float32);
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_post_pack",{"TQ_ROWS", "y","prod","w","eps"},{"out"},R"METAL(
    const int ROWS = TQ_ROWS[0];
uint lane=thread_index_in_simdgroup;
uint row=threadgroup_position_in_grid.x*4u+simdgroup_index_in_threadgroup;
if(row>=uint(ROWS))return;
float4 a;
if(Y_BF16) {
    const ushort4 uy=((const device ushort4*)y)[row*32u+lane];
    a=float4(as_type<float>(uint(uy.x)<<16),as_type<float>(uint(uy.y)<<16),
             as_type<float>(uint(uy.z)<<16),as_type<float>(uint(uy.w)<<16));
} else {
    const float4 a_raw=((const device float4*)y)[row*32u+lane];
    a=float4(float(bfloat16_t(a_raw.x)),float(bfloat16_t(a_raw.y)),
             float(bfloat16_t(a_raw.z)),float(bfloat16_t(a_raw.w)));
}
float inv=rsqrt(simd_sum(dot(a,a))/128.0f+eps);
const float4 wv=((const device float4*)w)[lane];
const size_t zrow=(size_t)(row/uint(HEADS))*LD+OFFSET+(row%uint(HEADS))*128u+lane*4u;
float4 g;
if(IS_BF16) {
    const ushort4 u=*(const device ushort4*)((const device ushort*)prod+zrow);
    g=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),
             as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
} else {
    const half4 h=*(const device half4*)((const device half*)prod+zrow);
    g=float4(float(bfloat16_t(float(h.x))),float(bfloat16_t(float(h.y))),
             float(bfloat16_t(float(h.z))),float(bfloat16_t(float(h.w))));
}
const float4 gate=1.0f/(1.0f+exp(-g));
const float4 res=(a*inv*wv)*(SIG_GATE?gate:(g*gate));
if(OUT_MODE==1) {
    for(uint e=0;e<4u;++e)((device bfloat16_t*)out)[row*128u+lane*4u+e]=bfloat16_t(res[e]);
} else if(OUT_MODE==2) {
    ((device half4*)out)[row*32u+lane]=half4(float4(float(bfloat16_t(res.x)),float(bfloat16_t(res.y)),
                                                    float(bfloat16_t(res.z)),float(bfloat16_t(res.w))));
} else {
    for(uint e=0;e<4u;++e)((device float*)out)[row*128u+lane*4u+e]=float(bfloat16_t(res[e]));
}
)METAL");
    return kernel({kernel_rows(rows), tqllm::mlx_backend::contig_rc(y),tqllm::mlx_backend::contig_rc(product),tqllm::mlx_backend::contig_rc(weight),mx::array(eps)},{y.shape()},
        {out_dt},{((rows+3)/4)*128,1,1},{128,1,1},
        {{"HEADS",y.shape(2)},{"LD",product.shape(1)},{"OFFSET",offset},
         {"SIG_GATE",int(sigmoid_gate)},{"IS_BF16",int(is_bf16)},{"Y_BF16",int(y_bf16)},{"OUT_MODE",out_mode}},
        std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}
// bf16(y) -> rms_norm(weight, eps) -> * (SIG_GATE ? sigmoid(z) : silu(z)) -> bf16, one simdgroup per (token, value head)
mx::array gdn_post_fused(const mx::array& y,const mx::array& z,const mx::array& weight,float eps,bool sigmoid_gate) {
    if(y.ndim()!=4 || y.shape(3)!=128 || z.shape()!=y.shape() || weight.shape()!=mx::Shape{128} ||
       y.dtype()!=mx::float32 || z.dtype()!=mx::float32 || weight.dtype()!=mx::float32)
        throw std::invalid_argument("invalid fused GDN output dimensions");
    const int rows=y.shape(1)*y.shape(2);
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_post_fused",{"TQ_ROWS", "y","z","w","eps"},{"out"},R"METAL(
    const int ROWS = TQ_ROWS[0];
uint lane=thread_index_in_simdgroup;
uint row=threadgroup_position_in_grid.x*4u+simdgroup_index_in_threadgroup;
if(row>=uint(ROWS))return;
float a[4];float ss=0.0f;
for(uint e=0;e<4u;++e) {a[e]=float(bfloat16_t(y[row*128u+lane*4u+e]));ss+=a[e]*a[e];}
ss=simd_sum(ss);
float inv=rsqrt(ss/128.0f+eps);
for(uint e=0;e<4u;++e) {
    uint i=row*128u+lane*4u+e;
    float g=z[i];
    float gate=1.0f/(1.0f+exp(-g));
    out[i]=float(bfloat16_t((a[e]*inv*w[lane*4u+e])*(SIG_GATE?gate:(g*gate))));
}
)METAL");
    return kernel({kernel_rows(rows), tqllm::mlx_backend::contig_rc(y),tqllm::mlx_backend::contig_rc(z),tqllm::mlx_backend::contig_rc(weight),mx::array(eps)},{y.shape()},{mx::float32},
        {((rows+3)/4)*128,1,1},{128,1,1},{{"SIG_GATE",int(sigmoid_gate)}},std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}

mx::array gdn_normalize(const mx::array& input,float scale,bool compiled) {
    if(input.ndim()!=4 || input.shape(3)<32 || input.shape(3)%32 || input.dtype()!=mx::float32)
        throw std::invalid_argument("invalid GDN normalization dimensions");
    static auto fused=mx::compile(normalize);
    auto factor=mx::array(scale);
    return compiled?fused({input,factor})[0]:normalize({input,factor})[0];
}
mx::array gdn_decay(const mx::array& alpha,const mx::array& bias,const mx::array& rate,bool compiled) {
    if(alpha.ndim()!=2 || bias.shape()!=mx::Shape{alpha.shape(1)} || rate.shape()!=bias.shape() ||
       alpha.dtype()!=mx::float32 || bias.dtype()!=mx::float32 || rate.dtype()!=mx::float32)
        throw std::invalid_argument("invalid GDN decay dimensions");
    static auto fused=mx::compile(decay);
    return compiled?fused({alpha,bias,rate})[0]:decay({alpha,bias,rate})[0];
}
// prefill chunks (no snapshots): 8 lanes per state row holding 16 columns each, so each token's two row reductions
// are 3 shuffle steps instead of 5 and a simdgroup carries 4 rows (fewer instructions per row and token; the scan is
// issue-bound). Same recurrence, different FP32 summation tree than the 32-lane scan below, which decode, verify and
// the compact tape keep.
GdnScan gdn_scan8(const mx::array& q,const mx::array& k,const mx::array& v,const mx::array& decay,const mx::array& beta,
    const mx::array& initial) {
    const int m=q.shape(1),kh=q.shape(2),vh=v.shape(2);
    static auto kernel8=mx::fast::metal_kernel("tqllm_gdn_scan8",{"TQ_ROWS", "q","k","v","decay","beta","initial"},{"out","states"},R"METAL(
    const int M = TQ_ROWS[0];
uint tid=thread_position_in_grid.x,head=thread_position_in_grid.z;
uint row=tid>>3,sub=tid&7u;
uint base=(head*128u+row)*128u+sub*16u;
float s[16];
for(uint j=0;j<4;++j) {float4 a=*((const device float4*)(initial+base+4u*j));s[4*j]=a.x;s[4*j+1]=a.y;s[4*j+2]=a.z;s[4*j+3]=a.w;}
for(uint t=0;t<M;++t) {
 uint at=(t*KH+head%KH)*128u+sub*16u;
 float key[16],query[16];
 for(uint j=0;j<4;++j) {
  float4 a=*((const device float4*)(k+at+4u*j)),b=*((const device float4*)(q+at+4u*j));
  key[4*j]=a.x;key[4*j+1]=a.y;key[4*j+2]=a.z;key[4*j+3]=a.w;query[4*j]=b.x;query[4*j+1]=b.y;query[4*j+2]=b.z;query[4*j+3]=b.w;
 }
 float d=decay[t*VH+head];
 float memory=0.0f;
 for(uint j=0;j<16;++j) {s[j]*=d;memory+=s[j]*key[j];}
 memory+=simd_shuffle_xor(memory,1u);memory+=simd_shuffle_xor(memory,2u);memory+=simd_shuffle_xor(memory,4u);
 float delta=(v[(t*VH+head)*128u+row]-memory)*beta[t*VH+head];
 float value=0.0f;
 for(uint j=0;j<16;++j) {s[j]=s[j]+key[j]*delta;value+=s[j]*query[j];}
 value+=simd_shuffle_xor(value,1u);value+=simd_shuffle_xor(value,2u);value+=simd_shuffle_xor(value,4u);
 if(sub==0)out[(t*VH+head)*128u+row]=value;
}
for(uint j=0;j<4;++j)*((device float4*)(states+base+4u*j))=float4(s[4*j],s[4*j+1],s[4*j+2],s[4*j+3]);
)METAL");
    auto r=kernel8({kernel_rows(m), tqllm::mlx_backend::contig_rc(q),tqllm::mlx_backend::contig_rc(k),tqllm::mlx_backend::contig_rc(v),tqllm::mlx_backend::contig_rc(decay),tqllm::mlx_backend::contig_rc(beta),
            tqllm::mlx_backend::contig_rc(initial)},{{1,m,vh,128},{1,vh,128,128}},{mx::float32,mx::float32},{1024,1,vh},{256,1,1},
            {{"KH",kh},{"VH",vh}},std::nullopt,false,mx::Device(mx::Device::gpu));
    return {r[0],r[1],std::nullopt,std::nullopt};
}
// gdn_scan8 with each 16-token block of k, q, the threadgroup's v rows and the gates staged once in threadgroup memory
// (as Splash's prefill scan, prefill/gdn.metal) instead of every simdgroup reading them from device memory per token;
// ROWS state rows per threadgroup. The per-row arithmetic is gdn_scan8's, so the outputs are equal bit for bit.
GdnScan gdn_scan8_staged(const mx::array& q,const mx::array& k,const mx::array& v,const mx::array& decay,const mx::array& beta,
    const mx::array& initial,int rows,bool state_f16) {
    const int m=q.shape(1),kh=q.shape(2),vh=v.shape(2);
    if(rows!=16 && rows!=32)throw std::invalid_argument("gdn_scan8_staged: 16 or 32 rows per threadgroup");
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_scan8_staged",{"TQ_ROWS", "q","k","v","decay","beta","initial"},{"out","states"},R"METAL(
    const int M = TQ_ROWS[0];
constexpr uint T8=uint(ROWS)*8u,B=16u;
threadgroup float kb[B*128u],qb[B*128u],vb[B*uint(ROWS)],db[B],bb[B];
uint lt=thread_position_in_threadgroup.x,head=threadgroup_position_in_grid.y;
uint row0=threadgroup_position_in_grid.x*uint(ROWS),lr=lt>>3,row=row0+lr,sub=lt&7u;
uint base=(head*128u+row)*128u+sub*16u;
float s[16];
for(uint j=0;j<4;++j) {
 float4 a=STATE_F16?float4(*((const device half4*)(initial+base+4u*j))):*((const device float4*)(initial+base+4u*j));
 s[4*j]=a.x;s[4*j+1]=a.y;s[4*j+2]=a.z;s[4*j+3]=a.w;
}
for(uint t0=0;t0<uint(M);t0+=B) {
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint e=lt*4u;e<B*128u;e+=T8*4u) {
  uint tt=t0+e/128u;float4 kv=float4(0.0f),qv=float4(0.0f);
  if(tt<uint(M)) {uint at=(tt*KH+head%KH)*128u+e%128u;kv=*((const device float4*)(k+at));qv=*((const device float4*)(q+at));}
  *((threadgroup float4*)(kb+e))=kv;*((threadgroup float4*)(qb+e))=qv;
 }
 for(uint e=lt;e<B*uint(ROWS);e+=T8) {uint tt=t0+e/uint(ROWS);vb[e]=tt<uint(M)?v[(tt*VH+head)*128u+row0+e%uint(ROWS)]:0.0f;}
 if(lt<B) {uint tt=t0+lt;db[lt]=tt<uint(M)?decay[tt*VH+head]:0.0f;bb[lt]=tt<uint(M)?beta[tt*VH+head]:0.0f;}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 const uint nb=min(B,uint(M)-t0);
 for(uint i=0;i<nb;++i) {
  float key[16],query[16];
  for(uint j=0;j<16;++j) {key[j]=kb[i*128u+sub*16u+j];query[j]=qb[i*128u+sub*16u+j];}
  float d=db[i];
  float memory=0.0f;
  for(uint j=0;j<16;++j) {s[j]*=d;memory+=s[j]*key[j];}
  memory+=simd_shuffle_xor(memory,1u);memory+=simd_shuffle_xor(memory,2u);memory+=simd_shuffle_xor(memory,4u);
  float delta=(vb[i*uint(ROWS)+lr]-memory)*bb[i];
  float value=0.0f;
  for(uint j=0;j<16;++j) {s[j]=s[j]+key[j]*delta;value+=s[j]*query[j];}
  value+=simd_shuffle_xor(value,1u);value+=simd_shuffle_xor(value,2u);value+=simd_shuffle_xor(value,4u);
  if(sub==0)out[((t0+i)*VH+head)*128u+row]=value;
 }
}
for(uint j=0;j<4;++j) {
 const float4 v4=float4(s[4*j],s[4*j+1],s[4*j+2],s[4*j+3]);
 if(STATE_F16)*((device half4*)(states+base+4u*j))=half4(v4);
 else *((device float4*)(states+base+4u*j))=v4;
}
)METAL");
    const mx::Dtype st_dt=state_f16?mx::float16:mx::float32;
    auto init=initial.dtype()==st_dt?initial:mx::astype(initial,st_dt);
    auto r=kernel({kernel_rows(m), tqllm::mlx_backend::contig_rc(q),tqllm::mlx_backend::contig_rc(k),tqllm::mlx_backend::contig_rc(v),tqllm::mlx_backend::contig_rc(decay),tqllm::mlx_backend::contig_rc(beta),
            tqllm::mlx_backend::contig_rc(init)},{{1,m,vh,128},{1,vh,128,128}},{mx::float32,st_dt},{128*8,vh,1},{rows*8,1,1},
            {{"KH",kh},{"VH",vh},{"ROWS",rows},{"STATE_F16",int(state_f16)}},std::nullopt,false,mx::Device(mx::Device::gpu));
    return {r[0],r[1],std::nullopt,std::nullopt};
}
GdnScan gdn_scan8_staged_bf16(const mx::array& q,const mx::array& k,const mx::array& v,const mx::array& decay,const mx::array& beta,
    const std::optional<mx::array>& state,int rows,bool state_f16,bool state_bf16) {
    if(q.ndim()!=4 || q.shape(0)!=1 || q.shape(1)<1 || q.shape(3)!=128 || q.dtype()!=mx::bfloat16 ||
       k.shape()!=q.shape() || k.dtype()!=mx::bfloat16 ||
       v.ndim()!=4 || v.shape(0)!=1 || v.shape(1)!=q.shape(1) || v.shape(3)!=128 || v.dtype()!=mx::bfloat16 ||
       q.shape(2)<1 || v.shape(2)%q.shape(2) ||
       decay.shape()!=mx::Shape{1,v.shape(1),v.shape(2)} || beta.shape()!=decay.shape() ||
       decay.dtype()!=mx::float32 || (beta.dtype()!=mx::float32 && beta.dtype()!=mx::bfloat16))
        throw std::invalid_argument("unsupported BF16 GDN scan dimensions");
    if(rows!=16 && rows!=32)throw std::invalid_argument("gdn_scan8_staged_bf16: 16 or 32 rows per threadgroup");
    const int m=q.shape(1),kh=q.shape(2),vh=v.shape(2);
    const bool beta_bf16=beta.dtype()==mx::bfloat16;
    const int st_mode=state_bf16?2:(state_f16?1:0);
    const mx::Dtype st_dt=st_mode==2?mx::bfloat16:(st_mode==1?mx::float16:mx::float32);
    auto initial=state?*state:mx::zeros({1,vh,128,128},st_dt);
    if(initial.shape()!=mx::Shape{1,vh,128,128} || (initial.dtype()!=mx::float32 && initial.dtype()!=mx::float16 && initial.dtype()!=mx::bfloat16))
        throw std::invalid_argument("invalid BF16 GDN scan state");
    if(initial.dtype()!=st_dt)initial=mx::astype(initial,st_dt);
    static const std::string scan_bf16_src=R"METAL(
const int M=TQ_ROWS[0];
constexpr uint T8=uint(ROWS)*8u,B=16u;
constexpr uint NK4=(B*128u)/(T8*4u),NV4=(B*uint(ROWS))/4u;
alignas(16) threadgroup bfloat kb[B*128u];
alignas(16) threadgroup bfloat qb[B*128u];
alignas(16) threadgroup bfloat vb[B*uint(ROWS)];
threadgroup float db[B],bb[B];
uint lt=thread_position_in_threadgroup.x,head=threadgroup_position_in_grid.y;
uint row0=threadgroup_position_in_grid.x*uint(ROWS),lr=lt>>3,row=row0+lr,sub=lt&7u;
uint base=(head*128u+row)*128u+sub*16u;
float4 s[4];
for(uint j=0u;j<4u;++j) {
    if(STATE_MODE==2) {
        const ushort4 u=*(const device ushort4*)((const device ushort*)initial+base+4u*j);
        s[j]=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
    } else if(STATE_MODE==1) {
        s[j]=float4(*((const device half4*)((const device half*)initial+base+4u*j)));
    } else {
        s[j]=*((const device float4*)((const device float*)initial+base+4u*j));
    }
}
bfloat4 kf[NK4],qf[NK4],vf=bfloat4(float4(0.0f));
float df=0.0f,bf=0.0f;
for(uint n=0u;n<NK4;++n) {kf[n]=bfloat4(float4(0.0f));qf[n]=bfloat4(float4(0.0f));}
#define GDN_BF_FETCH(START) {                                                                        \
    const uint _st=(START);                                                                          \
    for(uint n=0u;n<NK4;++n) {                                                                       \
        const uint e4=n*T8+lt;                                                                       \
        const uint tt=_st+(e4>>5);                                                                   \
        if(tt<uint(M)) {                                                                             \
            const size_t at=(size_t(tt)*uint(KH)+head%uint(KH))*128u+(e4&31u)*4u;                     \
            kf[n]=*(const device bfloat4*)((const device bfloat*)k+at);                              \
            qf[n]=*(const device bfloat4*)((const device bfloat*)q+at);                              \
        }                                                                                            \
    }                                                                                                \
    if(lt<NV4) {                                                                                     \
        const uint elem=lt*4u;                                                                       \
        const uint tt=_st+elem/uint(ROWS);                                                           \
        if(tt<uint(M)) {                                                                             \
            vf=*(const device bfloat4*)((const device bfloat*)v+(size_t(tt)*uint(VH)+head)*128u+row0+(elem%uint(ROWS))); \
        }                                                                                            \
    }                                                                                                \
    if(lt<B) {                                                                                       \
        const uint tt=_st+lt;                                                                        \
        if(tt<uint(M)) {                                                                             \
            const size_t gt=size_t(tt)*uint(VH)+head;                                                \
            df=decay[gt];                                                                            \
            bf=BETA_BF16?float(((const device bfloat*)beta)[gt]):((const device float*)beta)[gt];    \
        }                                                                                            \
    }                                                                                                \
}
#define GDN_BF_STAGE() {                                                                             \
    for(uint n=0u;n<NK4;++n) {                                                                       \
        const uint e4=n*T8+lt;                                                                       \
        ((threadgroup bfloat4*)kb)[e4]=kf[n];                                                        \
        ((threadgroup bfloat4*)qb)[e4]=qf[n];                                                        \
    }                                                                                                \
    if(lt<NV4) ((threadgroup bfloat4*)vb)[lt]=vf;                                                    \
    if(lt<B) {db[lt]=df;bb[lt]=bf;}                                                                  \
}
GDN_BF_FETCH(0u);
GDN_BF_STAGE();
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint t0=0u;t0<uint(M);t0+=B) {
    const bool more=t0+B<uint(M);
    if(more) {GDN_BF_FETCH(t0+B);}
    const uint nb=min(B,uint(M)-t0);
    for(uint i=0u;i<nb;++i) {
        const float d=db[i],b=bb[i];
        const threadgroup bfloat4* kp=(const threadgroup bfloat4*)(kb+i*128u+sub*16u);
        const threadgroup bfloat4* qp=(const threadgroup bfloat4*)(qb+i*128u+sub*16u);
        float4 kv[4],partial=float4(0.0f);
        for(uint c=0u;c<4u;++c) {
            kv[c]=float4(kp[c]);
            s[c]*=d;
            partial=fma(s[c],kv[c],partial);
        }
        float memory=(partial.x+partial.y)+(partial.z+partial.w);
        memory+=simd_shuffle_xor(memory,1u);
        memory+=simd_shuffle_xor(memory,2u);
        memory+=simd_shuffle_xor(memory,4u);
        const float delta=(float(vb[i*uint(ROWS)+lr])-memory)*b;
        partial=float4(0.0f);
        for(uint c=0u;c<4u;++c) {
            s[c]=fma(kv[c],float4(delta),s[c]);
            partial=fma(s[c],float4(qp[c]),partial);
        }
        float result=(partial.x+partial.y)+(partial.z+partial.w);
        result+=simd_shuffle_xor(result,1u);
        result+=simd_shuffle_xor(result,2u);
        result+=simd_shuffle_xor(result,4u);
        if(sub==0u) ((device bfloat*)out)[(size_t(t0+i)*uint(VH)+head)*128u+row]=bfloat(result);
    }
    if(more) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GDN_BF_STAGE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#undef GDN_BF_FETCH
#undef GDN_BF_STAGE
for(uint j=0u;j<4u;++j) {
    if(STATE_MODE==2) *((device ushort4*)((device ushort*)states+base+4u*j))=ushort4(as_type<ushort>(bfloat16_t(s[j].x)),as_type<ushort>(bfloat16_t(s[j].y)),as_type<ushort>(bfloat16_t(s[j].z)),as_type<ushort>(bfloat16_t(s[j].w)));
    else if(STATE_MODE==1) *((device half4*)((device half*)states+base+4u*j))=half4(s[j]);
    else *((device float4*)((device float*)states+base+4u*j))=s[j];
}
)METAL";
    // gdn_scan_r2: each thread keeps two state rows (lr, lr + ROWS/2), so every staged k / q read feeds 32 state
    // elements instead of 16 (half the threadgroup-memory traffic per FMA, half the threads); per-row op order is
    // unchanged, so the output is bitwise equal
    static const std::string scan_r2_src=R"METAL(
const int M=TQ_ROWS[0];
constexpr uint R=uint(RPT),HR=uint(ROWS)/R,NT=HR*8u,B=16u;
constexpr uint NK4=(B*128u)/(NT*4u),NV4=(B*uint(ROWS))/4u;
alignas(16) threadgroup bfloat kb[B*128u];
alignas(16) threadgroup bfloat qb[B*128u];
alignas(16) threadgroup bfloat vb[B*uint(ROWS)];
threadgroup float db[B],bb[B];
uint lt=thread_position_in_threadgroup.x,head=threadgroup_position_in_grid.y;
uint row0=threadgroup_position_in_grid.x*uint(ROWS),lr=lt>>3,sub=lt&7u;
float4 s[R][4];
for(uint r=0u;r<R;++r) {
    const uint base=(head*128u+row0+lr+r*HR)*128u+sub*16u;
    for(uint j=0u;j<4u;++j) {
        if(STATE_MODE==2) {
            const ushort4 u=*(const device ushort4*)((const device ushort*)initial+base+4u*j);
            s[r][j]=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
        } else if(STATE_MODE==1) {
            s[r][j]=float4(*((const device half4*)((const device half*)initial+base+4u*j)));
        } else {
            s[r][j]=*((const device float4*)((const device float*)initial+base+4u*j));
        }
    }
}
bfloat4 kf[NK4],qf[NK4],vf[(NV4+NT-1u)/NT];
float df=0.0f,bf=0.0f;
for(uint n=0u;n<NK4;++n) {kf[n]=bfloat4(float4(0.0f));qf[n]=bfloat4(float4(0.0f));}
for(uint n=0u;n<(NV4+NT-1u)/NT;++n) vf[n]=bfloat4(float4(0.0f));
#define GDN_R2_FETCH(START) {                                                                        \
    const uint _st=(START);                                                                          \
    for(uint n=0u;n<NK4;++n) {                                                                       \
        const uint e4=n*NT+lt;                                                                       \
        const uint tt=_st+(e4>>5);                                                                   \
        if(tt<uint(M)) {                                                                             \
            const size_t at=(size_t(tt)*uint(KH)+head%uint(KH))*128u+(e4&31u)*4u;                     \
            kf[n]=*(const device bfloat4*)((const device bfloat*)k+at);                              \
            qf[n]=*(const device bfloat4*)((const device bfloat*)q+at);                              \
        }                                                                                            \
    }                                                                                                \
    for(uint n=0u;n<(NV4+NT-1u)/NT;++n) {                                                            \
        const uint e=n*NT+lt;                                                                        \
        const uint elem=e*4u;                                                                        \
        const uint tt=_st+elem/uint(ROWS);                                                           \
        if(e<NV4 && tt<uint(M)) {                                                                    \
            vf[n]=*(const device bfloat4*)((const device bfloat*)v+(size_t(tt)*uint(VH)+head)*128u+row0+(elem%uint(ROWS))); \
        }                                                                                            \
    }                                                                                                \
    if(lt<B) {                                                                                       \
        const uint tt=_st+lt;                                                                        \
        if(tt<uint(M)) {                                                                             \
            const size_t gt=size_t(tt)*uint(VH)+head;                                                \
            df=decay[gt];                                                                            \
            bf=BETA_BF16?float(((const device bfloat*)beta)[gt]):((const device float*)beta)[gt];    \
        }                                                                                            \
    }                                                                                                \
}
#define GDN_R2_STAGE() {                                                                             \
    for(uint n=0u;n<NK4;++n) {                                                                       \
        const uint e4=n*NT+lt;                                                                       \
        ((threadgroup bfloat4*)kb)[e4]=kf[n];                                                        \
        ((threadgroup bfloat4*)qb)[e4]=qf[n];                                                        \
    }                                                                                                \
    for(uint n=0u;n<(NV4+NT-1u)/NT;++n) if(n*NT+lt<NV4) ((threadgroup bfloat4*)vb)[n*NT+lt]=vf[n];   \
    if(lt<B) {db[lt]=df;bb[lt]=bf;}                                                                  \
}
GDN_R2_FETCH(0u);
GDN_R2_STAGE();
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint t0=0u;t0<uint(M);t0+=B) {
    const bool more=t0+B<uint(M);
    if(more) {GDN_R2_FETCH(t0+B);}
    const uint nb=min(B,uint(M)-t0);
    for(uint i=0u;i<nb;++i) {
        const float d=db[i],b=bb[i];
        const threadgroup bfloat4* kp=(const threadgroup bfloat4*)(kb+i*128u+sub*16u);
        const threadgroup bfloat4* qp=(const threadgroup bfloat4*)(qb+i*128u+sub*16u);
        float4 kv[4],p[R];
        for(uint r=0u;r<R;++r) p[r]=float4(0.0f);
        for(uint c=0u;c<4u;++c) {
            kv[c]=float4(kp[c]);
            for(uint r=0u;r<R;++r) {s[r][c]*=d; p[r]=fma(s[r][c],kv[c],p[r]);}
        }
        float mm[R];
        for(uint r=0u;r<R;++r) mm[r]=(p[r].x+p[r].y)+(p[r].z+p[r].w);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],1u);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],2u);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],4u);
        for(uint r=0u;r<R;++r) {mm[r]=(float(vb[i*uint(ROWS)+lr+r*HR])-mm[r])*b; p[r]=float4(0.0f);}
        for(uint c=0u;c<4u;++c) {
            const float4 qv=float4(qp[c]);
            for(uint r=0u;r<R;++r) {s[r][c]=fma(kv[c],float4(mm[r]),s[r][c]); p[r]=fma(s[r][c],qv,p[r]);}
        }
        for(uint r=0u;r<R;++r) mm[r]=(p[r].x+p[r].y)+(p[r].z+p[r].w);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],1u);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],2u);
        for(uint r=0u;r<R;++r) mm[r]+=simd_shuffle_xor(mm[r],4u);
        if(sub==0u) for(uint r=0u;r<R;++r) ((device bfloat*)out)[(size_t(t0+i)*uint(VH)+head)*128u+row0+lr+r*HR]=bfloat(mm[r]);
    }
    if(more) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GDN_R2_STAGE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#undef GDN_R2_FETCH
#undef GDN_R2_STAGE
for(uint r=0u;r<R;++r) {
    const uint base=(head*128u+row0+lr+r*HR)*128u+sub*16u;
    for(uint j=0u;j<4u;++j) {
        if(STATE_MODE==2) *((device ushort4*)((device ushort*)states+base+4u*j))=ushort4(as_type<ushort>(bfloat16_t(s[r][j].x)),as_type<ushort>(bfloat16_t(s[r][j].y)),as_type<ushort>(bfloat16_t(s[r][j].z)),as_type<ushort>(bfloat16_t(s[r][j].w)));
        else if(STATE_MODE==1) *((device half4*)((device half*)states+base+4u*j))=half4(s[r][j]);
        else *((device float4*)((device float*)states+base+4u*j))=s[r][j];
    }
}
)METAL";
    static const int rpt=tqllm::debug_on("gdn_scan_r2")?std::max(1,tqllm::debug_int("gdn_scan_r2")):2;  // default 2 (8K +0.9%)
    static const bool r2=rpt>1;
    if(r2)rows=16;  // 4096 rows x 32 heads: 2 rows/thread 16/TG 3.97 ms, 32/TG 4.21, 1 row/thread 4.56
    static auto kernel=r2 ? mx::fast::metal_kernel("tqllm_gdn_scan8_staged_bf16_r2",{"TQ_ROWS","q","k","v","decay","beta","initial"},{"out","states"},scan_r2_src)
                          : mx::fast::metal_kernel("tqllm_gdn_scan8_staged_bf16",{"TQ_ROWS","q","k","v","decay","beta","initial"},{"out","states"},scan_bf16_src);
    const int tpr=8/(r2?rpt:1);
    auto r=kernel({kernel_rows(m),tqllm::mlx_backend::contig_rc(q),tqllm::mlx_backend::contig_rc(k),tqllm::mlx_backend::contig_rc(v),tqllm::mlx_backend::contig_rc(decay),tqllm::mlx_backend::contig_rc(beta),
            tqllm::mlx_backend::contig_rc(initial)},{{1,m,vh,128},{1,vh,128,128}},{mx::bfloat16,st_dt},{128*tpr,vh,1},{rows*tpr,1,1},
            r2?std::vector<std::pair<std::string,mx::fast::TemplateArg>>{{"KH",kh},{"VH",vh},{"ROWS",rows},{"STATE_MODE",st_mode},{"BETA_BF16",int(beta_bf16)},{"RPT",rpt}}
              :std::vector<std::pair<std::string,mx::fast::TemplateArg>>{{"KH",kh},{"VH",vh},{"ROWS",rows},{"STATE_MODE",st_mode},{"BETA_BF16",int(beta_bf16)}},
            std::nullopt,false,mx::Device(mx::Device::gpu));
    return {r[0],r[1],std::nullopt,std::nullopt};
}
GdnScan gdn_scan(const mx::array& q,const mx::array& k,const mx::array& v,
    const mx::array& decay,const mx::array& beta,const std::optional<mx::array>& state,bool snapshots,bool compact,bool state_f16,bool state_bf16) {
    if(q.ndim()!=4 || q.shape(0)!=1 || q.shape(3)!=128 || q.dtype()!=mx::float32 || k.shape()!=q.shape() ||
       k.dtype()!=mx::float32 || v.ndim()!=4 || v.shape(0)!=1 || v.shape(1)!=q.shape(1) ||
       v.shape(3)!=128 || v.dtype()!=mx::float32 || q.shape(2)<1 || v.shape(2)%q.shape(2) ||
       decay.shape()!=mx::Shape{1,v.shape(1),v.shape(2)} || beta.shape()!=decay.shape() ||
       decay.dtype()!=mx::float32 || beta.dtype()!=mx::float32)
        throw std::invalid_argument("unsupported GDN scan dimensions");
    const int m=q.shape(1),kh=q.shape(2),vh=v.shape(2);
    if(compact && (!snapshots || m>16))
        throw std::invalid_argument("compact GDN tape requires prefix snapshots and 1-8 tokens");
    const mx::Dtype st_dt=state_bf16?mx::bfloat16:(state_f16?mx::float16:mx::float32);
    auto initial=state?*state:mx::zeros({1,vh,128,128},st_dt);
    if(initial.shape()!=mx::Shape{1,vh,128,128} || (initial.dtype()!=mx::float32 && initial.dtype()!=mx::float16 && initial.dtype()!=mx::bfloat16))
        throw std::invalid_argument("invalid GDN scan state");
    // long scans: 16 rows per threadgroup (j816: equal output to gdn_scan8, gdn_scan 833 -> 619 ms; tests/mlx_gdn_scan8
    // keeps gdn_scan8 and 32 rows as references)
    if(!snapshots && !compact && m>=64)return gdn_scan8_staged(q,k,v,decay,beta,initial,32,state_f16);
    if(initial.dtype()!=mx::float32)initial=mx::astype(initial,mx::float32);
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_scan",{"TQ_ROWS", "q","k","v","decay","beta","initial"},{"out","states","deltas"},R"METAL(
    const int M = TQ_ROWS[0];
uint lane=thread_position_in_threadgroup.x;
uint row=thread_position_in_grid.y,head=thread_position_in_grid.z;
uint base=(head*128u+row)*128u+lane*4u;
float4 s=*((const device float4*)(initial+base));
for(uint t=0;t<M;++t) {
 uint at=(t*KH+head%KH)*128u+lane*4u;
 float4 key=*((const device float4*)(k+at));
 float4 query=*((const device float4*)(q+at));
 s*=decay[t*VH+head];
 float memory=0.0f;
 for(uint j=0;j<4;++j)memory+=s[j]*key[j];
 memory=simd_sum(memory);
 float delta=(v[(t*VH+head)*128u+row]-memory)*beta[t*VH+head];
 if(COMPACT && lane==0)deltas[(t*VH+head)*128u+row]=delta;
 float value=0.0f;
 for(uint j=0;j<4;++j) {s[j]=s[j]+key[j]*delta;value+=s[j]*query[j];}
 value=simd_sum(value);
 if(lane==0)out[(t*VH+head)*128u+row]=value;
 if((SNAPSHOTS && !COMPACT) || t+1==M) {
  uint offset=((SNAPSHOTS && !COMPACT)?t:0u)*VH*128u*128u+base;
  *((device float4*)(states+offset))=s;
 }
}
)METAL");
    auto result=kernel({kernel_rows(m), tqllm::mlx_backend::contig_rc(q),tqllm::mlx_backend::contig_rc(k),tqllm::mlx_backend::contig_rc(v),tqllm::mlx_backend::contig_rc(decay),
        tqllm::mlx_backend::contig_rc(beta),tqllm::mlx_backend::contig_rc(initial)},{{1,m,vh,128},{snapshots&&!compact?m:1,vh,128,128},compact?mx::Shape{m,vh,128}:mx::Shape{1}},
        {mx::float32,mx::float32,mx::float32},{32,128,vh},{32,4,1},{{"KH",kh},{"VH",vh},{"SNAPSHOTS",snapshots},{"COMPACT",compact}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    auto final=snapshots&&!compact?mx::slice(result[1],{m-1,0,0,0},{m,vh,128,128}):result[1];
    if(state_bf16)final=mx::astype(final,mx::bfloat16);
    else if(state_f16)final=mx::astype(final,mx::float16);
    return {result[0],final,snapshots&&!compact?std::optional<mx::array>(result[1]):std::nullopt,
        compact?std::optional<mx::array>(result[2]):std::nullopt};
}
// One threadgroup of TG threads per value head (1024; fewer where the GPU does not allow 1024, issue #55): thread =
// (state row r = tid / 8 + pass * TG / 8, lane sub = tid % 8) holding state columns [16 sub, 16 sub + 16) of row r, the
// 128 rows in 1024 / TG passes (rows are independent: the same arithmetic per row at every TG). Prep (conv + silu for
// q, k, v of every token, gates, q / k norms) goes to threadgroup memory once, the token recurrence then needs only
// 8-lane shuffles, and the gated norm over the 128 rows of each token runs after one barrier. Same per-token arithmetic for m = 1 and m = 16 (verify == AR).
GdnStep gdn_step_fused(const mx::array& joined,const mx::array& weights,const mx::array& alpha,const mx::array& beta,
    const mx::array& bias,const mx::array& rate,const mx::array& z,const mx::array& norm_weight,float eps,float query_scale,
    const std::optional<mx::array>& state,int kh,int vh,bool sigmoid_gate,bool state_bf16) {
    if(joined.ndim()!=2 || joined.shape(0)<4)throw std::invalid_argument("invalid fused GDN step dimensions");
    const int n=joined.shape(0),width=joined.shape(1);
    return gdn_step_fused(mx::slice(joined,{0,0},{3,width}),mx::slice(joined,{3,0},{n,width}),weights,alpha,beta,bias,rate,z,
                          norm_weight,eps,query_scale,state,kh,vh,0,0,0,nullptr,0,sigmoid_gate,false,state_bf16);
}
GdnStep gdn_step_fused(const mx::array& prev,const mx::array& rows,const mx::array& weights,const mx::array& input,
    const mx::array& ab,const mx::array& bias,const mx::array& rate,const mx::array& z,const mx::array& norm_weight,
    float eps,float query_scale,const std::optional<mx::array>& state,int kh,int vh,int row_stride,int z_stride,int z_offset,
    const mx::array* parents,int threads,bool sigmoid_gate,bool state_f16,bool state_bf16) {
    const int m=rows.ndim()==2?rows.shape(0):0,width=2*kh*128+vh*128;
    if(threads!=0 && (threads<32 || threads>1024 || (threads&(threads-1))))
        throw std::invalid_argument("fused GDN step threads: a power of two in 32 .. 1024");
    if(parents && (parents->shape()!=mx::Shape{m} || parents->dtype()!=mx::int32))
        throw std::invalid_argument("fused GDN step parents: int32 [m]");
    const int rs=row_stride>0?row_stride:width,zs=z_stride>0?z_stride:vh*128;
    if(rows.ndim()!=2 || rows.shape(1)!=rs || rs<width || zs<vh*128 || z_offset<0 || z_offset+vh*128>zs)
        throw std::invalid_argument("invalid fused GDN step packed product layout");
    const bool gates_given=input.ndim()==2 && input.shape(1)==vh;  // alpha / beta [m, vh] already projected
    const bool inp_fp16=!gates_given && input.dtype()==mx::float16;
    const bool f32=prev.dtype()==mx::float32 && rows.dtype()==mx::float32 && weights.dtype()==mx::float32 &&
        (inp_fp16 || input.dtype()==mx::float32) &&
        ab.dtype()==mx::float32 && bias.dtype()==mx::float32 && rate.dtype()==mx::float32 && z.dtype()==mx::float32 &&
        norm_weight.dtype()==mx::float32;
    if(!f32 || m<1 || m>32 || kh<1 || vh<kh || vh%kh || width!=2*kh*128+vh*128 || prev.shape()!=mx::Shape{3,width} ||
       weights.shape()!=mx::Shape{width,4} ||
       (gates_given && (input.shape()!=mx::Shape{m,vh} || ab.shape()!=input.shape())) || bias.shape()!=mx::Shape{vh} ||
       rate.shape()!=bias.shape() || z.shape()!=mx::Shape{m,zs} || norm_weight.shape()!=mx::Shape{128})
        throw std::invalid_argument("invalid fused GDN step dimensions");
    const int st_mode=state_bf16?2:(state_f16?1:0);
    const mx::Dtype st_dt=st_mode==2?mx::bfloat16:(st_mode==1?mx::float16:mx::float32);
    auto initial=state?(*state):mx::zeros({1,vh,128,128},st_dt);
    if(initial.shape()!=mx::Shape{1,vh,128,128} || (initial.dtype()!=mx::float32 && initial.dtype()!=mx::float16 && initial.dtype()!=mx::bfloat16))
        throw std::invalid_argument("invalid fused GDN step state");
    if(initial.dtype()!=st_dt)initial=mx::astype(initial,st_dt);
    static const std::string body=R"METAL(
const uint tid=thread_position_in_threadgroup.x,head=threadgroup_position_in_grid.y;
const uint khead=head%uint(KH),sub=tid&7u;
constexpr uint NSG=uint(TG)/32u;  // simdgroups
const uint qoff=khead*128u,koff=uint(KH)*128u+khead*128u,voff=2u*uint(KH)*128u+head*128u;
// 17-32 rows (M > 16): the queries and the recurrence outputs live in device scratch (qx, ox) instead of threadgroup
// memory, so keys, values and gates still fit 32 KB; the values and their arithmetic are the same
threadgroup float qs[M>16?1:M*128];
threadgroup float ks[M*128];
threadgroup bfloat16_t vs[M*128];  // BF16-rounded values: exact in BF16, so 16 tokens fit 32 KB
threadgroup float os[M>16?1:M*128];
threadgroup float dec[M];
threadgroup float bet[M];
// prep: conv + silu, one (token, channel) per iteration; channels 0-127 q, 128-255 k, 256-383 v. Strict fp here
// only (as gdn_convolve_native / gdn_gates_native); the recurrence below keeps the default contraction of gdn_scan
// and gdn_replay_prefix so a replayed partial accept equals repeated single-token steps bit for bit
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
for(uint i=tid;i<uint(M)*384u;i+=uint(TG)) {
    const uint t=i/384u,ch=i%384u;
    const uint col=ch<128u?qoff+ch:ch<256u?koff+(ch-128u):voff+(ch-256u);
    float sum=0.0f;
    // the 4 conv taps of token t walk its ancestors: index c of [prev; rows] (rows at c >= 3); a row's predecessor is
    // its parent row (par, -1 = the last history row), a history row's is the one before it. A chain (par[t] = t - 1)
    // reads rows t .. t + 3, the plain sequence
    uint taps[4];
    taps[3]=t+3u;
    for(int u=2;u>=0;--u) {const uint c=taps[u+1];taps[u]=c>=3u?(par[c-3u]<0?2u:uint(par[c-3u])+3u):c-1u;}
    for(uint tap=0;tap<4u;++tap) {
        const uint r=taps[tap];  // row r of [prev; rows]
        sum=sum+(r<3u?prev[r*uint(WIDTH)+col]:rows[(r-3u)*uint(RS)+col])*weights[col*4u+tap];
    }
    const float rounded=float(bfloat16_t(sum));
    const float gate=1.0f/(1.0f+exp(-rounded));
    const float y=float(bfloat16_t(rounded*gate));
    if(ch<128u) {if(M>16)qx[(head*uint(M)+t)*128u+ch]=y;else qs[t*128u+ch]=y;}
    else if(ch<256u)ks[t*128u+ch-128u]=y;else vs[t*128u+ch-256u]=bfloat16_t(y);
}
}
// ABF: deterministic NS-chunk reduction (#163 and TG-invariant bit-for-bit across all TG sizes)
threadgroup float abv[2*M];
if(ABF) {
    const uint g=tid>>5,lane=tid&31u;
    constexpr uint NS=(uint(HID)%512u==0u)?4u:1u, KSPLIT=uint(HID)/NS;
    threadgroup float ab_part[2*M*4];
    for(uint gg=g;gg<2u*uint(M)*NS;gg+=NSG) {
        const uint p2=gg/NS,sp=gg%NS,t=p2>>1,which=p2&1u,c0=sp*KSPLIT,c1=c0+KSPLIT;
        const device float* wr=B+(which*uint(VH)+head)*uint(HID)+lane*4u;
        float acc=0.0f;
        if(INP_FP16) {
            const device half* xr=(const device half*)A+t*uint(HID)+lane*4u;
            for(uint c=c0;c<c1;c+=128u) {
                const float4 xv=float4(*((const device half4*)(xr+c))),wv=*((const device float4*)(wr+c));
                acc+=xv.x*wv.x;acc+=xv.y*wv.y;acc+=xv.z*wv.z;acc+=xv.w*wv.w;
            }
        } else {
            const device float* xr=(const device float*)A+t*uint(HID)+lane*4u;
            for(uint c=c0;c<c1;c+=128u) {
                const float4 xv=*((const device float4*)(xr+c)),wv=*((const device float4*)(wr+c));
                acc+=xv.x*wv.x;acc+=xv.y*wv.y;acc+=xv.z*wv.z;acc+=xv.w*wv.w;
            }
        }
        acc=simd_sum(acc);
        if(lane==0) {if(NS==1u)abv[p2]=float(bfloat16_t(acc));else ab_part[gg]=acc;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(NS>1u) {
        for(uint p2=tid;p2<2u*uint(M);p2+=uint(TG)) {
            float tot=ab_part[p2*NS];
            for(uint sp=1u;sp<NS;++sp)tot+=ab_part[p2*NS+sp];
            abv[p2]=float(bfloat16_t(tot));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if(tid<uint(M)) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    const float dt=(ABF?abv[tid*2u]:A[tid*uint(VH)+head])+bias[head];
    const float softplus=max(dt,0.0f)+log1p(exp(-abs(dt)));
    dec[tid]=exp(softplus*rate[head]);
    bet[tid]=1.0f/(1.0f+exp(-(ABF?abv[tid*2u+1u]:B[tid*uint(VH)+head])));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(M>16)threadgroup_barrier(mem_flags::mem_device);
// q / k normalization: simdgroup g < 2 M handles (token g / 2, q or k), 32 lanes x 4 channels
if(M>16) {  // the same per-vector arithmetic, queries in device scratch, two (token, q | k) vectors per simdgroup
    const uint g=tid>>5,lane=tid&31u;
    for(uint gg=g;gg<2u*uint(M);gg+=NSG) {
        const uint t=gg>>1;
        const bool key=(gg&1u)!=0u;
        float x4[4];float ss=0.0f;
        for(uint e=0;e<4u;++e) {x4[e]=key?ks[t*128u+lane*4u+e]:qx[(head*uint(M)+t)*128u+lane*4u+e];ss+=x4[e]*x4[e];}
        ss=simd_sum(ss);
        const float factor=rsqrt(ss+1e-6f)*(key?1.0f:qscale);
        for(uint e=0;e<4u;++e) {
            const float v=x4[e]*factor;
            if(key)ks[t*128u+lane*4u+e]=v;else qx[(head*uint(M)+t)*128u+lane*4u+e]=v;
        }
    }
} else {
    const uint lane=tid&31u;
    for(uint g=tid>>5;g<2u*uint(M);g+=NSG) {
        threadgroup float* vec=(g&1u)?ks+(g>>1)*128u:qs+(g>>1)*128u;
        float ss=0.0f;
        for(uint e=0;e<4u;++e) {const float x=vec[lane*4u+e];ss+=x*x;}
        ss=simd_sum(ss);
        const float factor=rsqrt(ss+1e-6f)*((g&1u)?1.0f:qscale);
        for(uint e=0;e<4u;++e)vec[lane*4u+e]=vec[lane*4u+e]*factor;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(M>16)threadgroup_barrier(mem_flags::mem_device);
// recurrence over the tokens; the 8 lanes of a row reduce with xor shuffles inside their simdgroup
for(uint pass=0;pass<1024u/uint(TG);++pass) {
const uint row=(tid>>3)+pass*(uint(TG)/8u);
float s[16];
{
    if(STATE_MODE==2) {
        const device ushort4* src=(const device ushort4*)((const device ushort*)initial+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j) {const ushort4 v=src[j];s[j*4u+0u]=as_type<float>(uint(v.x)<<16);s[j*4u+1u]=as_type<float>(uint(v.y)<<16);s[j*4u+2u]=as_type<float>(uint(v.z)<<16);s[j*4u+3u]=as_type<float>(uint(v.w)<<16);}
    } else if(STATE_MODE==1) {
        const device half4* src=(const device half4*)((const device half*)initial+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j) {const float4 v=float4(src[j]);s[j*4u+0u]=v.x;s[j*4u+1u]=v.y;s[j*4u+2u]=v.z;s[j*4u+3u]=v.w;}
    } else {
        const device float4* src=(const device float4*)((const device float*)initial+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j) {const float4 v=src[j];s[j*4u+0u]=v.x;s[j*4u+1u]=v.y;s[j*4u+2u]=v.z;s[j*4u+3u]=v.w;}
    }
}
// token tree: a token whose parent is not the token just stepped restarts and replays its ancestors (same arithmetic,
// outputs dropped), so every token sees exactly its own path's state; a chain never replays. Every branch descends from
// row 0, so a tree (TREE) keeps the state after row 0 and after the latest depth-1 row (parent 0) and restarts from the
// deeper one on the new token's path
int cur=-1,n1=-1;
float s0[16],s1[16];
for(uint t=0;t<uint(M);++t) {
    if(par[t]!=cur) {
        uint path[M>16?32:16];uint depth=0;
        for(int a=par[t];a>=0;a=par[a])path[depth++]=uint(a);
        uint first=depth;
        if(TREE && depth>1u && int(path[depth-2u])==n1) {  // path[depth - 2] is the depth-1 row held in s1
            for(uint j=0;j<16u;++j)s[j]=s1[j];
            first=depth-2u;
        } else if(TREE && depth>0u) {  // path[depth - 1] is row 0
            for(uint j=0;j<16u;++j)s[j]=s0[j];
            first=depth-1u;
        } else {
            if(STATE_MODE==2) {
                const device ushort4* src=(const device ushort4*)((const device ushort*)initial+(head*128u+row)*128u+sub*16u);
                for(uint j=0;j<4u;++j) {const ushort4 v=src[j];s[j*4u+0u]=as_type<float>(uint(v.x)<<16);s[j*4u+1u]=as_type<float>(uint(v.y)<<16);s[j*4u+2u]=as_type<float>(uint(v.z)<<16);s[j*4u+3u]=as_type<float>(uint(v.w)<<16);}
            } else if(STATE_MODE==1) {
                const device half4* src=(const device half4*)((const device half*)initial+(head*128u+row)*128u+sub*16u);
                for(uint j=0;j<4u;++j) {const float4 v=float4(src[j]);s[j*4u+0u]=v.x;s[j*4u+1u]=v.y;s[j*4u+2u]=v.z;s[j*4u+3u]=v.w;}
            } else {
                const device float4* src=(const device float4*)((const device float*)initial+(head*128u+row)*128u+sub*16u);
                for(uint j=0;j<4u;++j) {const float4 v=src[j];s[j*4u+0u]=v.x;s[j*4u+1u]=v.y;s[j*4u+2u]=v.z;s[j*4u+3u]=v.w;}
            }
        }
        for(uint c=first;c>0;--c) {
            const uint u=path[c-1u];
            const float d=dec[u],b=bet[u];
            const threadgroup float* ku=ks+u*128u+sub*16u;
            float memory=0.0f;
            for(uint j=0;j<16u;++j) {s[j]*=d;memory+=s[j]*ku[j];}
            memory+=simd_shuffle_xor(memory,1u);memory+=simd_shuffle_xor(memory,2u);memory+=simd_shuffle_xor(memory,4u);
            const float delta=(float(vs[u*128u+row])-memory)*b;
            for(uint j=0;j<16u;++j)s[j]=s[j]+ku[j]*delta;
            if(TREE && par[u]==0) {for(uint j=0;j<16u;++j)s1[j]=s[j];n1=int(u);}
        }
    }
    const float d=dec[t],b=bet[t];
    const threadgroup float* kt=ks+t*128u+sub*16u;
    const threadgroup float* qt=qs+t*128u+sub*16u;
    float memory=0.0f;
    for(uint j=0;j<16u;++j) {s[j]*=d;memory+=s[j]*kt[j];}
    memory+=simd_shuffle_xor(memory,1u);memory+=simd_shuffle_xor(memory,2u);memory+=simd_shuffle_xor(memory,4u);
    const float delta=(float(vs[t*128u+row])-memory)*b;
    float value=0.0f;
    if(M>16) {  // the same update, the query from device scratch
        const device float* qd=qx+(head*uint(M)+t)*128u+sub*16u;
        for(uint j=0;j<16u;++j) {s[j]=s[j]+kt[j]*delta;value+=s[j]*qd[j];}
    } else {
        for(uint j=0;j<16u;++j) {s[j]=s[j]+kt[j]*delta;value+=s[j]*qt[j];}
    }
    value+=simd_shuffle_xor(value,1u);value+=simd_shuffle_xor(value,2u);value+=simd_shuffle_xor(value,4u);
    if(sub==0u) {
        if(M>16)ox[(head*uint(M)+t)*128u+row]=value;else os[t*128u+row]=value;
        deltas[(t*uint(VH)+head)*128u+row]=delta;
    }
    if(TREE && t==0u)for(uint j=0;j<16u;++j)s0[TREE?j:0u]=s[j];
    if(TREE && par[t]==0) {for(uint j=0;j<16u;++j)s1[TREE?j:0u]=s[j];n1=int(t);}
    cur=int(t);
}
// the final state is read only when every row is accepted, i.e. when the rows form a chain; a branched tree's accept
// rebuilds the state from the tape
bool chain=true;
if(TREE)for(uint t=0;t<uint(M);++t)chain=chain && par[t]==int(t)-1;
if(chain) {
    if(STATE_MODE==2) {
        device ushort4* dst=(device ushort4*)((device ushort*)state+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j)dst[j]=ushort4(as_type<ushort>(bfloat16_t(s[j*4u+0u])),as_type<ushort>(bfloat16_t(s[j*4u+1u])),as_type<ushort>(bfloat16_t(s[j*4u+2u])),as_type<ushort>(bfloat16_t(s[j*4u+3u])));
    } else if(STATE_MODE==1) {
        device half4* dst=(device half4*)((device half*)state+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j)dst[j]=half4(s[j*4u+0u],s[j*4u+1u],s[j*4u+2u],s[j*4u+3u]);
    } else {
        device float4* dst=(device float4*)((device float*)state+(head*128u+row)*128u+sub*16u);
        for(uint j=0;j<4u;++j)dst[j]=float4(s[j*4u+0u],s[j*4u+1u],s[j*4u+2u],s[j*4u+3u]);
    }
}
}
// tape: normalized keys (key-head threadgroups), decay, conv history (rows M .. M + 2 of joined)
if(head<uint(KH))for(uint i=tid;i<uint(M)*128u;i+=uint(TG))keys[((i>>7)*uint(KH)+head)*128u+(i&127u)]=ks[i];
if(tid<uint(M))decay[tid*uint(VH)+head]=dec[tid];
for(uint i=tid;i<384u;i+=uint(TG)) {
    const uint r=i>>7,c=i&127u,j=uint(M)+r,dst=r*uint(WIDTH);  // history row r = row M + r of [prev; rows]
    const device float* src=j<3u?prev+j*uint(WIDTH):rows+(j-3u)*uint(RS);
    history[dst+voff+c]=src[voff+c];
    if(head<uint(KH)) {history[dst+qoff+c]=src[qoff+c];history[dst+koff+c]=src[koff+c];}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(M>16)threadgroup_barrier(mem_flags::mem_device);
// gated norm per token: simdgroup t < M, 32 lanes x 4 rows; bf16(o) -> rms_norm(w, eps) -> * silu(z) -> bf16
{
    const uint lane=tid&31u;
    for(uint g=tid>>5;g<uint(M);g+=NSG) {
        float a[4];float ss=0.0f;
        for(uint e=0;e<4u;++e) {
            a[e]=float(bfloat16_t(M>16?ox[(head*uint(M)+g)*128u+lane*4u+e]:os[g*128u+lane*4u+e]));ss+=a[e]*a[e];
        }
        ss=simd_sum(ss);
        const float inv=rsqrt(ss/128.0f+eps);
        for(uint e=0;e<4u;++e) {
            const uint r=lane*4u+e,i=(g*uint(VH)+head)*128u+r;
            const float zz=z[g*uint(ZS)+uint(ZOFF)+head*128u+r];
            const float gate=1.0f/(1.0f+exp(-zz));
            out[i]=half(float(bfloat16_t((a[e]*inv*w[r])*(SIG_GATE?gate:(zz*gate)))));  // BF16 value as the FP16 ssm_out input
        }
    }
}
)METAL";
    static auto kernel=mx::fast::metal_kernel("tqllm_gdn_step_fused",
        {"prev","rows","weights","A","B","bias","rate","z","w","eps","qscale","initial","par"},
        {"out","state","deltas","keys","decay","history","qx","ox"},body);
    static auto kernel_ab=mx::fast::metal_kernel("tqllm_gdn_step_fused_ab",
        {"prev","rows","weights","A","B","bias","rate","z","w","eps","qscale","initial","par"},
        {"out","state","deltas","keys","decay","history","qx","ox"},body);
    const bool abf=input.ndim()==2 && input.shape(1)!=vh;  // [m, hidden] input + [2 vh, hidden] weights instead of alpha / beta
    const int hid=abf?input.shape(1):0;
    if(abf && (input.shape(0)!=m || hid<128 || hid%128 || ab.shape()!=mx::Shape{2*vh,hid} || ab.dtype()!=mx::float32 || (!inp_fp16 && input.dtype()!=mx::float32)))
        throw std::invalid_argument("invalid fused GDN step alpha / beta projection");
    // the largest threadgroup this specialization runs at on this GPU (#55): once, on zero inputs of the same shapes
    const auto spec=std::to_string(m)+","+std::to_string(kh)+","+std::to_string(vh)+","+std::to_string(int(abf))+","+std::to_string(int(inp_fp16))+","+std::to_string(hid)+","+
        std::to_string(rs)+","+std::to_string(zs)+","+std::to_string(z_offset)+","+std::to_string(int(parents!=nullptr))+","+
        std::to_string(int(sigmoid_gate))+","+std::to_string(st_mode);
    const int tg=threads>0?threads:fit_threadgroup("fused GDN step",spec,{1024,512,256,128,64,32},[&](int t) {
        const auto zero=[](const mx::array& a) {return mx::zeros(a.shape(),a.dtype());};
        const auto chain=mx::subtract(mx::arange(m,mx::int32),mx::array(1,mx::int32));
        auto r=gdn_step_fused(zero(prev),zero(rows),zero(weights),zero(input),zero(ab),zero(bias),zero(rate),zero(z),zero(norm_weight),
                              eps,query_scale,std::nullopt,kh,vh,row_stride,z_stride,z_offset,parents?&chain:nullptr,t,sigmoid_gate,state_f16,state_bf16);
        mx::eval({r.out,r.state,r.deltas,r.keys,r.decay,r.history});
    });
    if(tg==0)throw std::runtime_error("fused GDN step: this GPU runs none of its threadgroup sizes");
    auto result=(abf?kernel_ab:kernel)({tqllm::mlx_backend::contig_rc(prev),tqllm::mlx_backend::contig_rc(rows),tqllm::mlx_backend::contig_rc(weights),tqllm::mlx_backend::contig_rc(input),tqllm::mlx_backend::contig_rc(ab),
        tqllm::mlx_backend::contig_rc(bias),tqllm::mlx_backend::contig_rc(rate),tqllm::mlx_backend::contig_rc(z),tqllm::mlx_backend::contig_rc(norm_weight),mx::array(eps),
        mx::array(query_scale),tqllm::mlx_backend::contig_rc(initial),
        parents?tqllm::mlx_backend::contig_rc(*parents):shape_constant("chain_parents",{m},[&] {return mx::subtract(mx::arange(m,mx::int32),mx::array(1,mx::int32));})},
        {{m,vh*128},{1,vh,128,128},{m,vh,128},{1,m,kh,128},{1,m,vh},{3,width},{vh,m>16?m:1,128},{vh,m>16?m:1,128}},
        {mx::float16,st_dt,mx::float32,mx::float32,mx::float32,mx::float32,mx::float32,mx::float32},
        {tg,vh,1},{tg,1,1},{{"M",m},{"KH",kh},{"VH",vh},{"WIDTH",width},{"ABF",int(abf)},{"INP_FP16",int(inp_fp16)},
         {"HID",hid},{"RS",rs},{"ZS",zs},{"ZOFF",z_offset},{"TREE",int(parents!=nullptr)},
         {"SIG_GATE",int(sigmoid_gate)},{"STATE_MODE",st_mode},{"TG",tg}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    return {result[0],result[1],result[2],result[3],result[4],result[5]};
}
// Chunked gated delta rule for prefill (no per-token snapshots). Same recurrence as gdn_scan
// (s *= a; d = (v - s k) b; s += d k^T; o = s q) over sub-chunks of c tokens, g the cumulative decay inside a sub-chunk:
//   T = (I + diag(b) A)^-1,  A_tj = (g_t / g_j) k_t.k_j (j < t);  Uv = T diag(b) V,  W = T diag(b g) K
//   U_j = Uv_j - W_j S_j^T,  S_{j+1} = g_C S_j + (U_j * g_C / g)^T K_j   (the only sequential part)
//   O = diag(g) Q S_j^T + (Q K^T * G, causal incl. diagonal) U_j
// T by forward substitution (a power-series product loses everything to cancellation on near-identical keys).
mx::array gdn_replay_prefix(const mx::array& keys,const mx::array& decay,const mx::array& deltas,
    const std::optional<mx::array>& initial,int count,const mx::array* row_idx,bool state_f16,bool state_bf16) {
    if(keys.ndim()!=4 || keys.shape(0)!=1 || keys.shape(2)<1 || keys.shape(3)!=128 || keys.dtype()!=mx::float32 ||
       deltas.ndim()!=3 || deltas.shape(0)!=keys.shape(1) || deltas.shape(1)<1 || deltas.shape(2)!=128 ||
       deltas.dtype()!=mx::float32 || deltas.shape(1)%keys.shape(2) ||
       decay.shape()!=mx::Shape{1,keys.shape(1),deltas.shape(1)} || decay.dtype()!=mx::float32 ||
       count<1 || count>keys.shape(1) || keys.shape(1)>32 ||
       (row_idx && (row_idx->shape()!=mx::Shape{count} || row_idx->dtype()!=mx::int32)))
        throw std::invalid_argument("invalid compact GDN prefix tape");
    const int kh=keys.shape(2),vh=deltas.shape(1);
    const int st_mode=state_bf16?2:(state_f16?1:0);
    const mx::Dtype st_dt=st_mode==2?mx::bfloat16:(st_mode==1?mx::float16:mx::float32);
    auto state=initial?*initial:mx::zeros({1,vh,128,128},st_dt);
    if(state.shape()!=mx::Shape{1,vh,128,128} || (state.dtype()!=mx::float32 && state.dtype()!=mx::float16 && state.dtype()!=mx::bfloat16))
        throw std::invalid_argument("invalid compact GDN initial state");
    if(state.dtype()!=st_dt)state=mx::astype(state,st_dt);
    static auto replay=mx::fast::metal_kernel("tqllm_gdn_replay_prefix",{"keys","decay","deltas","initial","idx"},{"state"},R"METAL(
uint i=thread_position_in_grid.x;
if(i>=VH*128u*128u/4u)return;
uint head=i/(128u*32u),row=(i/32u)%128u,col=(i%32u)*4u;
float4 s;
if(STATE_MODE==2) {
    ushort4 u=((const device ushort4*)initial)[i];
    s=float4(as_type<float>(uint(u.x)<<16),as_type<float>(uint(u.y)<<16),as_type<float>(uint(u.z)<<16),as_type<float>(uint(u.w)<<16));
} else if(STATE_MODE==1) {
    s=float4(((const device half4*)initial)[i]);
} else {
    s=((const device float4*)initial)[i];
}
for(uint t=0;t<COUNT;++t) {
 uint src_t=USE_IDX?uint(idx[t]):t;
 float4 key=*((const device float4*)(keys+(src_t*KH+head%KH)*128u+col));
 float delta=deltas[(src_t*VH+head)*128u+row];
 s*=decay[src_t*VH+head];
 for(uint j=0;j<4;++j)s[j]=s[j]+key[j]*delta;
}
if(STATE_MODE==2)((device ushort4*)state)[i]=ushort4(as_type<ushort>(bfloat16_t(s.x)),as_type<ushort>(bfloat16_t(s.y)),as_type<ushort>(bfloat16_t(s.z)),as_type<ushort>(bfloat16_t(s.w)));
else if(STATE_MODE==1)((device half4*)state)[i]=half4(s);
else ((device float4*)state)[i]=s;
)METAL");
    const mx::array dummy=shape_constant("gdn_replay_idx0",{1},[] {return mx::zeros({1},mx::int32);});
    return replay({tqllm::mlx_backend::contig_rc(keys),tqllm::mlx_backend::contig_rc(decay),tqllm::mlx_backend::contig_rc(deltas),tqllm::mlx_backend::contig_rc(state),
                   row_idx?tqllm::mlx_backend::contig_rc(*row_idx):dummy},
        {{1,vh,128,128}},{st_dt},{vh*128*32,1,1},{256,1,1},
        {{"VH",vh},{"KH",kh},{"COUNT",count},{"USE_IDX",int(row_idx!=nullptr)},{"STATE_MODE",st_mode}},
        std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}
}
