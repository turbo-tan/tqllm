#include "dflash_mlx.hpp"
#include <array>
#include <stdexcept>
#include <string>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;
// One launch per call (was ~12 small ops): y = bf(w0 * x[t] + w1 * x[t - 1]) with w = dynamic (per group) + base (per
// column), the same FP32 products and sum order as the op graph (contraction off); with a residual, bf(residual + y)
mx::array dflash_conv(const mx::array& x,const mx::array& dynamic,const mx::array& base,int group,int side,
                      const std::optional<mx::array>& residual) {
    if(x.ndim()!=2 || (x.dtype()!=mx::float32 && x.dtype()!=mx::bfloat16) || group<1 || x.shape(1)%group || side<0 || side>1 ||
       dynamic.shape()!=mx::Shape{x.shape(0),4*x.shape(1)/group} || base.size()!=size_t(4*x.shape(1)) ||
       (residual && residual->shape()!=x.shape()))
        throw std::invalid_argument("invalid DFlash convolution shape");
    static auto kernel=mx::fast::metal_kernel("tqllm_dflash_conv",{"x","dynamic","base","residual"},{"y"},R"METAL(
#pragma clang fp contract(off)
const uint i=thread_position_in_grid.x;
if(i>=uint(M)*uint(H))return;
const uint r=i/uint(H),col=i%uint(H),c0=2u*uint(SIDE),c1=c0+1u,gi=col/uint(GROUP);
const float w0=float(dynamic[r*4u*uint(G)+c0*uint(G)+gi])+float(base[c0*uint(H)+col]);
const float w1=float(dynamic[r*4u*uint(G)+c1*uint(G)+gi])+float(base[c1*uint(H)+col]);
const float x0=float(x[i]);
const float x1=r>0u?float(x[i-uint(H)]):0.0f;
float acc=0.0f+w0*x0;
acc=acc+w1*x1;
float out=float(bfloat16_t(acc));
if(RES)out=float(bfloat16_t(float(residual[i])+out));
y[i]=YT(out);
)METAL");
    const int m=x.shape(0),h=x.shape(1);
    auto res=residual?mx::contiguous(*residual):mx::zeros({1},mx::float32);
    const auto out_dt=residual?residual->dtype():x.dtype();
    return kernel({mx::contiguous(x),mx::contiguous(dynamic),mx::contiguous(mx::reshape(base,{4*h})),res},
                  {{m,h}},{out_dt},{m*h,1,1},{256,1,1},
                  {{"XT",x.dtype()},{"DT",dynamic.dtype()},{"BT",base.dtype()},{"RT",res.dtype()},{"YT",out_dt},
                   {"M",m},{"H",h},{"G",h/group},{"GROUP",group},{"SIDE",side},{"RES",bool(residual)}},
                  std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}

// Two passes, one simdgroup each: every 2048-column chunk of a row keeps its own top 16 (per lane a 16-entry list, then
// 16 rounds of simd max), then one simdgroup per row takes the top 16 of the chunk winners. Replaces argpartition over
// [16, 248K] (j776: 2.9 ms of a 13.6 ms draft); the set equals argpartition's whenever the 16th value is not tied.
std::pair<mx::array,mx::array> dflash_top16(const mx::array& logits,int limit) {
    if(logits.ndim()!=2 || logits.shape(1)<16)throw std::invalid_argument("invalid DFlash top-16 logits");
    const int n=limit>0?limit:logits.shape(1);
    if(n<16 || n>logits.shape(1))throw std::invalid_argument("invalid DFlash top-16 limit");
    constexpr int chunk=2048;
    const int rows=logits.shape(0),chunks=(n+chunk-1)/chunk;
    // LOAD(c): value and id of candidate c of this row; list order: larger value first, ties lower id
    auto body=[](const char* load)->std::string {return std::string(R"METAL(
const uint lane=thread_index_in_simdgroup;
const uint part=threadgroup_position_in_grid.x,row=threadgroup_position_in_grid.y;
const uint begin=part*uint(SPAN),end=min(begin+uint(SPAN),uint(N));
float v[16];uint id[16];
for(uint j=0;j<16u;++j){v[j]=-INFINITY;id[j]=0xffffffffu;}
float lo=-INFINITY;uint lo_id=0xffffffffu,lo_at=0;
for(uint c=begin+lane;c<end;c+=32u) {
    )METAL")+load+R"METAL(
    if(x>lo || (x==lo && xi<lo_id)) {
        for(uint j=0;j<16u;++j)if(j==lo_at){v[j]=x;id[j]=xi;}
        lo=v[0];lo_id=id[0];lo_at=0;
        for(uint j=1;j<16u;++j)if(v[j]<lo || (v[j]==lo && id[j]>lo_id)){lo=v[j];lo_id=id[j];lo_at=j;}
    }
}
for(uint k=0;k<16u;++k) {
    float best=v[0];uint best_id=id[0];
    for(uint j=1;j<16u;++j)if(v[j]>best || (v[j]==best && id[j]<best_id)){best=v[j];best_id=id[j];}
    const float top=simd_max(best);
    const uint top_id=simd_min(best==top?best_id:0xffffffffu);
    if(lane==0u){values[(row*uint(PARTS)+part)*16u+k]=top;ids[(row*uint(PARTS)+part)*16u+k]=top_id;}
    for(uint j=0;j<16u;++j)if(id[j]==top_id && v[j]==top){v[j]=-INFINITY;id[j]=0xffffffffu;}
}
)METAL";};
    static auto first=mx::fast::metal_kernel("tqllm_dflash_top16_chunks",{"logits"},{"values","ids"},
        body("const float x=float(logits[row*uint(STRIDE)+c]);const uint xi=c;"));
    static auto second=mx::fast::metal_kernel("tqllm_dflash_top16_merge",{"in_values","in_ids"},{"values","ids"},
        body("const float x=in_values[row*uint(N)+c];const uint xi=in_ids[row*uint(N)+c];"));
    const auto gpu=mx::Device(mx::Device::gpu);
    auto src=(logits.dtype()==mx::float32 || logits.dtype()==mx::bfloat16 || logits.dtype()==mx::float16)
        ?mx::contiguous(logits):mx::contiguous(mx::astype(logits,mx::float32));
    auto part=first({src},{{rows,chunks*16},{rows,chunks*16}},{mx::float32,mx::uint32},
                    {32*chunks,rows,1},{32,1,1},{{"T",src.dtype()},{"N",n},{"STRIDE",int(src.shape(1))},{"SPAN",chunk},{"PARTS",chunks}},
                    std::nullopt,false,gpu);
    auto top=second({part[0],part[1]},{{rows,16},{rows,16}},{mx::float32,mx::uint32},
                    {32,rows,1},{32,1,1},{{"N",chunks*16},{"SPAN",chunks*16},{"PARTS",1}},std::nullopt,false,gpu);
    return {top[1],top[0]};
}
mx::array dflash_select(const mx::array& mapped,const mx::array& unary,const mx::array& gate,
    const mx::array& successors,const mx::array& predecessors,uint32_t anchor,int count) {
    if(anchor>=uint32_t(predecessors.shape(0)))throw std::invalid_argument("invalid DFlash selector dimensions");
    return dflash_select(mapped,unary,gate,successors,predecessors,mx::array(anchor),count);
}
mx::array dflash_select(const mx::array& mapped,const mx::array& unary,const mx::array& gate,
    const mx::array& successors,const mx::array& predecessors,const mx::array& anchor_id,int count) {
    const int R=mapped.ndim()==2?mapped.shape(0):0;  // draft block rows (8, or 16: DFlash2 block_rows)
    if((R!=8 && R!=16) || mapped.shape()!=mx::Shape{R,16} || mapped.dtype()!=mx::uint32 ||
       unary.shape()!=mapped.shape() || unary.dtype()!=mx::float32 ||
       gate.shape()!=mx::Shape{R,256} || gate.dtype()!=mx::float32 ||
       successors.shape()!=mx::Shape{R,16,256} || successors.dtype()!=mx::float32 ||
       predecessors.ndim()!=2 || predecessors.shape(1)!=256 || predecessors.dtype()!=mx::bfloat16 ||
       anchor_id.ndim()!=0 || anchor_id.dtype()!=mx::uint32 || count<1 || count>R-1)
        throw std::invalid_argument("invalid DFlash selector dimensions");
    static auto select=mx::fast::metal_kernel("tqllm_dflash_select",
        {"mapped","unary","gate","successors","predecessors","anchor"},{"tokens"},R"METAL(
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint lane=thread_position_in_threadgroup.x;
uint previous=anchor;
for(uint step=1;step<=COUNT;++step) {
 float maximum=-INFINITY;
 uint winner=0;
 for(uint candidate=0;candidate<16u;++candidate) {
  float sum=0.0f;
  for(uint block=0;block<2u;++block)for(uint j=0;j<4u;++j) {
   uint col=block*128u+lane*4u+j;
   float weighted=float(predecessors[previous*256u+col])*gate[step*256u+col];
   float product=successors[(step*16u+candidate)*256u+col]*weighted;
   sum=sum+product;
  }
  float score=simd_sum(sum)+unary[step*16u+candidate];
  if(score>maximum) {maximum=score;winner=candidate;}
 }
 previous=mapped[step*16u+winner];
 if(previous>=VOCAB) {
  if(lane==0)for(uint rest=step;rest<=COUNT;++rest)tokens[rest-1u]=VOCAB;
  return;
 }
 if(lane==0)tokens[step-1u]=previous;
}
)METAL");
    return select({mx::contiguous(mapped),mx::contiguous(unary),mx::contiguous(gate),
        mx::contiguous(successors),mx::contiguous(predecessors),anchor_id},
        {{count}},{mx::uint32},{32,1,1},{32,1,1},
        {{"COUNT",count},{"VOCAB",predecessors.shape(0)}},std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}

std::array<mx::array,5> dflash_select_tree(const mx::array& mapped,const mx::array& unary,const mx::array& gate,
    const mx::array& successors,const mx::array& predecessors,const mx::array& anchor_id,
    int nodes,int children,float tau,float edge) {
    const int R=mapped.ndim()==2?mapped.shape(0):0;
    if((R!=8 && R!=16) || mapped.shape()!=mx::Shape{R,16} || mapped.dtype()!=mx::uint32 ||
       unary.shape()!=mapped.shape() || unary.dtype()!=mx::float32 ||
       gate.shape()!=mx::Shape{R,256} || gate.dtype()!=mx::float32 ||
       successors.shape()!=mx::Shape{R,16,256} || successors.dtype()!=mx::float32 ||
       predecessors.ndim()!=2 || predecessors.shape(1)!=256 || predecessors.dtype()!=mx::bfloat16 ||
       anchor_id.ndim()!=0 || anchor_id.dtype()!=mx::uint32 || nodes<2 || nodes>16 || children<1 || children>16)
        throw std::invalid_argument("invalid DFlash tree selector dimensions");
    static auto tree_k=mx::fast::metal_kernel("tqllm_dflash_select_tree",
        {"mapped","unary","gate","successors","predecessors","anchor","params"},
        {"tokens","parents","depths","anc_node","conv_p"},R"METAL(
const uint lane=thread_position_in_threadgroup.x;
const float tau=params[0], ew=params[1];
threadgroup float f_score[256];
threadgroup int f_parent[256], f_depth[256];
threadgroup uint f_tok[256];
threadgroup uint s_tok[16];
threadgroup int s_par[16], s_dep[16], s_anc[16][8], s_cp[16][3];
threadgroup float cand_sc[16];
threadgroup int cur_par, cur_dep, fn;
threadgroup uint cur_tok;
threadgroup float cur_sc;
if(lane==0u) {
    fn=0;
    s_tok[0]=anchor; s_par[0]=-1; s_dep[0]=0;
    s_anc[0][0]=0; for(int d=1; d<8; ++d) s_anc[0][d]=-1;
    s_cp[0][0]=-3; s_cp[0][1]=-2; s_cp[0][2]=-1;
    cur_tok=anchor; cur_par=0; cur_dep=0; cur_sc=0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for(int row=0; row<NODES; ++row) {
    const int dep=cur_dep;
    const uint ptok=cur_tok;
    if(dep < MAX_DEPTH && ptok < uint(VOCAB)) {
        const uint step=uint(dep+1);
        for(uint c=0; c<16u; ++c) {
            float sum=0.0f;
            for(uint block=0; block<2u; ++block) for(uint j=0; j<4u; ++j) {
                const uint col=block*128u+lane*4u+j;
                const float w=float(predecessors[size_t(ptok)*256u+col])*gate[step*256u+col];
                sum=fma(successors[(step*16u+c)*256u+col], w, sum);
            }
            const float sc=(unary[step*16u+c]+ew*simd_sum(sum))/tau;
            if(lane==0u) cand_sc[c]=sc;
        }
        if(lane==0u) {
            float mxv=-INFINITY;
            for(int c=0; c<16; ++c) mxv=max(mxv, cand_sc[c]);
            float z=0.0f;
            for(int c=0; c<16; ++c) z+=exp(cand_sc[c]-mxv);
            const float lse=mxv+log(z);
            int ord[16];
            for(int c=0; c<16; ++c) { cand_sc[c]-=lse; ord[c]=c; }
            for(int i=0; i<CHILDREN; ++i) {
                int best=i;
                for(int j=i+1; j<16; ++j) {
                    if(cand_sc[ord[j]]>cand_sc[ord[best]] ||
                       (cand_sc[ord[j]]==cand_sc[ord[best]] && ord[j]<ord[best])) best=j;
                }
                const int tmp=ord[i]; ord[i]=ord[best]; ord[best]=tmp;
                const int c=ord[i];
                if(fn < 256) {
                    f_score[fn]=cur_sc+cand_sc[c];
                    f_parent[fn]=row;
                    f_depth[fn]=dep+1;
                    f_tok[fn]=mapped[step*16u+uint(c)];
                    ++fn;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(row+1 >= NODES) break;
    if(lane==0u) {
        int best=0;
        for(int i=1; i<fn; ++i) {
            if(f_score[i]>f_score[best] ||
               (f_score[i]==f_score[best] && (f_parent[i]<f_parent[best] ||
                (f_parent[i]==f_parent[best] && f_tok[i]<f_tok[best])))) best=i;
        }
        const float bsc=f_score[best];
        const int bpar=f_parent[best], bdep=f_depth[best];
        const uint btok=f_tok[best];
        --fn;
        if(best < fn) {
            f_score[best]=f_score[fn]; f_parent[best]=f_parent[fn];
            f_depth[best]=f_depth[fn]; f_tok[best]=f_tok[fn];
        }
        const int nr=row+1;
        s_tok[nr]=btok; s_par[nr]=bpar; s_dep[nr]=bdep;
        for(int d=0; d<8; ++d) s_anc[nr][d]=(d<bdep)?s_anc[bpar][d]:(d==bdep?nr:-1);
        s_cp[nr][0]=s_cp[bpar][1]; s_cp[nr][1]=s_cp[bpar][2]; s_cp[nr][2]=bpar;
        cur_tok=btok; cur_par=nr; cur_dep=bdep; cur_sc=bsc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(lane < uint(NODES)) {
    tokens[lane]=s_tok[lane];
    parents[lane]=s_par[lane];
    depths[lane]=s_dep[lane];
    for(int d=0; d<8; ++d) anc_node[lane*8u+uint(d)]=s_anc[lane][d];
    conv_p[lane*3u+0u]=s_cp[lane][0];
    conv_p[lane*3u+1u]=s_cp[lane][1];
    conv_p[lane*3u+2u]=s_cp[lane][2];
}
)METAL");
    const float prm[2]={tau, edge};
    auto out=tree_k({mx::contiguous(mapped),mx::contiguous(unary),mx::contiguous(gate),
        mx::contiguous(successors),mx::contiguous(predecessors),anchor_id,mx::array(prm,{2},mx::float32)},
        {{nodes},{nodes},{nodes},{nodes,8},{nodes,3}},
        {mx::uint32,mx::int32,mx::int32,mx::int32,mx::int32},
        {32,1,1},{32,1,1},
        {{"NODES",nodes},{"CHILDREN",children},{"MAX_DEPTH",R-1},{"VOCAB",predecessors.shape(0)}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    return {out[0],out[1],out[2],out[3],out[4]};
}

std::array<mx::array,5> dflash_select_tree_fast(const mx::array& mapped_tail,const mx::array& unary_tail,
    const mx::array& gate_tail,const mx::array& successor_table,const mx::array& predecessors,
    const mx::array& anchor_id,int nodes,int children,float tau,float edge,mx::array* path_lp) {
    const int D_MAX=mapped_tail.ndim()==2?mapped_tail.shape(0):0;
    if(D_MAX<1 || D_MAX>15 || mapped_tail.shape()!=mx::Shape{D_MAX,16} || mapped_tail.dtype()!=mx::uint32 ||
       unary_tail.shape()!=mapped_tail.shape() || unary_tail.dtype()!=mx::float32 ||
       gate_tail.shape()!=mx::Shape{D_MAX,256} ||
       successor_table.ndim()!=2 || successor_table.shape(1)!=256 || successor_table.dtype()!=mx::bfloat16 ||
       predecessors.shape()!=successor_table.shape() || predecessors.dtype()!=mx::bfloat16 ||
       anchor_id.ndim()!=0 || anchor_id.dtype()!=mx::uint32 || nodes<2 || nodes>16 || children<1 || children>16)
        throw std::invalid_argument("invalid DFlash fast tree selector dimensions");
    static auto tree_k=mx::fast::metal_kernel("tqllm_dflash_select_tree_fast",
        {"mapped","unary","gate","succ_tab","predecessors","anchor","params"},
        {"tokens","parents","depths","anc_node","conv_p","path_lp"},R"METAL(
const uint lane=thread_position_in_threadgroup.x;
const float tau=params[0], ew=params[1];
threadgroup float f_score[256];
threadgroup int f_parent[256], f_depth[256];
threadgroup uint f_tok[256];
threadgroup uint s_tok[16];
threadgroup int s_par[16], s_dep[16], s_anc[16][8], s_cp[16][3];
threadgroup float cand_sc[16], s_sc[16];
threadgroup int cur_par, cur_dep, fn;
threadgroup uint cur_tok;
threadgroup float cur_sc;
if(lane==0u) {
    fn=0;
    s_tok[0]=anchor; s_par[0]=-1; s_dep[0]=0; s_sc[0]=0.0f;
    s_anc[0][0]=0; for(int d=1; d<8; ++d) s_anc[0][d]=-1;
    s_cp[0][0]=-3; s_cp[0][1]=-2; s_cp[0][2]=-1;
    cur_tok=anchor; cur_par=0; cur_dep=0; cur_sc=0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for(int row=0; row<NODES; ++row) {
    const int dep=cur_dep;
    const uint ptok=cur_tok;
    if(dep < MAX_DEPTH && ptok < uint(VOCAB)) {
        const uint step=uint(dep);
        float pw[8];
        for(uint block=0; block<2u; ++block) for(uint j=0; j<4u; ++j) {
            const uint col=block*128u+lane*4u+j;
            pw[block*4u+j]=float(predecessors[size_t(ptok)*256u+col])*float(gate[step*256u+col]);
        }
        for(uint c=0; c<16u; ++c) {
            const uint ctok=mapped[step*16u+c];
            float sum=0.0f;
            if(ctok < uint(VOCAB)) {
                const device bfloat16_t* sr=succ_tab+size_t(ctok)*256u;
                for(uint block=0; block<2u; ++block) for(uint j=0; j<4u; ++j)
                    sum=fma(float(sr[block*128u+lane*4u+j]), pw[block*4u+j], sum);
            }
            const float sc=(unary[step*16u+c]+ew*simd_sum(sum))/tau;
            if(lane==0u) cand_sc[c]=sc;
        }
        if(lane==0u) {
            float mxv=-INFINITY;
            for(int c=0; c<16; ++c) mxv=max(mxv, cand_sc[c]);
            float z=0.0f;
            for(int c=0; c<16; ++c) z+=exp(cand_sc[c]-mxv);
            const float lse=mxv+log(z);
            int ord[16];
            for(int c=0; c<16; ++c) { cand_sc[c]-=lse; ord[c]=c; }
            for(int i=0; i<CHILDREN; ++i) {
                int best=i;
                for(int j=i+1; j<16; ++j) {
                    if(cand_sc[ord[j]]>cand_sc[ord[best]] ||
                       (cand_sc[ord[j]]==cand_sc[ord[best]] && ord[j]<ord[best])) best=j;
                }
                const int tmp=ord[i]; ord[i]=ord[best]; ord[best]=tmp;
                const int c=ord[i];
                if(fn < 256) {
                    f_score[fn]=cur_sc+cand_sc[c];
                    f_parent[fn]=row;
                    f_depth[fn]=dep+1;
                    f_tok[fn]=mapped[step*16u+uint(c)];
                    ++fn;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(row+1 >= NODES) break;
    if(lane==0u) {
        int best=0;
        for(int i=1; i<fn; ++i) {
            if(f_score[i]>f_score[best] ||
               (f_score[i]==f_score[best] && (f_parent[i]<f_parent[best] ||
                (f_parent[i]==f_parent[best] && f_tok[i]<f_tok[best])))) best=i;
        }
        const float bsc=f_score[best];
        const int bpar=f_parent[best], bdep=f_depth[best];
        const uint btok=f_tok[best];
        --fn;
        if(best < fn) {
            f_score[best]=f_score[fn]; f_parent[best]=f_parent[fn];
            f_depth[best]=f_depth[fn]; f_tok[best]=f_tok[fn];
        }
        const int nr=row+1;
        s_tok[nr]=btok; s_par[nr]=bpar; s_dep[nr]=bdep; s_sc[nr]=bsc;
        for(int d=0; d<8; ++d) s_anc[nr][d]=(d<bdep)?s_anc[bpar][d]:(d==bdep?nr:-1);
        s_cp[nr][0]=s_cp[bpar][1]; s_cp[nr][1]=s_cp[bpar][2]; s_cp[nr][2]=bpar;
        cur_tok=btok; cur_par=nr; cur_dep=bdep; cur_sc=bsc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(lane < uint(NODES)) {
    tokens[lane]=s_tok[lane];
    parents[lane]=s_par[lane];
    depths[lane]=s_dep[lane];
    path_lp[lane]=s_sc[lane];
    for(int d=0; d<8; ++d) anc_node[lane*8u+uint(d)]=s_anc[lane][d];
    conv_p[lane*3u+0u]=s_cp[lane][0];
    conv_p[lane*3u+1u]=s_cp[lane][1];
    conv_p[lane*3u+2u]=s_cp[lane][2];
}
)METAL");
    const float prm[2]={tau, edge};
    auto out=tree_k({mx::contiguous(mapped_tail),mx::contiguous(unary_tail),mx::contiguous(gate_tail),
        mx::contiguous(successor_table),mx::contiguous(predecessors),anchor_id,mx::array(prm,{2},mx::float32)},
        {{nodes},{nodes},{nodes},{nodes,8},{nodes,3},{nodes}},
        {mx::uint32,mx::int32,mx::int32,mx::int32,mx::int32,mx::float32},
        {32,1,1},{32,1,1},
        {{"GT",gate_tail.dtype()},{"NODES",nodes},{"CHILDREN",children},{"MAX_DEPTH",D_MAX},{"VOCAB",predecessors.shape(0)}},
        std::nullopt,false,mx::Device(mx::Device::gpu));
    if(path_lp) *path_lp=out[5];
    return {out[0],out[1],out[2],out[3],out[4]};
}

std::pair<mx::array,mx::array> dflash_kv_heads(const mx::array& kv,const mx::array& k_norm,
    int G,const mx::array& pos,float eps,float theta) {
    const int m=kv.shape(0);
    static const char* src=R"METAL(
    const uint d=thread_position_in_threadgroup.x;
    const uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;
    const uint hr=threadgroup_position_in_grid.y;
    const int h=int(hr/uint(M)),r=int(hr%uint(M));
    const float xv=float(kv[size_t(r)*(2*G*128)+h*128+int(d)]);
    if(h>=G) {
        v_out[(size_t(h-G)*M+r)*128+int(d)]=bfloat16_t(xv);
        return;
    }
    threadgroup float red[4],vals[128];
    const float s=simd_sum(xv*xv);
    if(lane==0u) red[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv=rsqrt((red[0]+red[1]+red[2]+red[3])/128.0f+float(prm[0]));
    vals[d]=float(bfloat16_t(xv*inv*float(kn[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_d=d&63u;
    const float freq=pow(float(prm[1]),-float(2u*half_d)/128.0f);
    const float ang=float(pos_arr[0]+r)*freq;
    const float cs=cos(ang),sn=sin(ang);
    const float a=vals[half_d],b=vals[half_d+64u];
    k_out[(size_t(h)*M+r)*128+int(d)]=bfloat16_t(d<64u?(a*cs-b*sn):(a*sn+b*cs));
)METAL";
    static auto kernel=mx::fast::metal_kernel("tqllm_dflash_kv_heads",{"kv","kn","pos_arr","prm"},{"k_out","v_out"},src);
    const float prm[2]={eps,theta};
    auto r=kernel({mx::contiguous(kv),k_norm,mx::reshape(mx::astype(pos,mx::int32),{1}),mx::array(prm,{2},mx::float32)},
                  {{1,G,m,128},{1,G,m,128}},{mx::bfloat16,mx::bfloat16},
                  {128,2*G*m,1},{128,1,1},{{"KT",kv.dtype()},{"G",G},{"M",m}},
                  std::nullopt,false,mx::Device(mx::Device::gpu));
    return {r[0],r[1]};
}

std::pair<mx::array,mx::array> dflash_kv_heads(const mx::array& kv,const mx::array& k_norm,
    int G,int pos,float eps,float theta) {
    return dflash_kv_heads(kv,k_norm,G,mx::array(&pos,{1},mx::int32),eps,theta);
}

std::array<mx::array,3> dflash_qkv_heads(const mx::array& qkv,const mx::array& q_norm,const mx::array& k_norm,
    int H,int G,const mx::array& pos,float eps,float theta) {
    const int n=qkv.shape(0),total_heads=H+2*G;
    static const char* src=R"METAL(
    const uint d=thread_position_in_threadgroup.x;
    const uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;
    const uint hr=threadgroup_position_in_grid.y;
    const int h=int(hr/uint(N)),r=int(hr%uint(N));
    const int total_c=(H+2*G)*128;
    const float xv=float(qkv[size_t(r)*total_c+h*128+int(d)]);
    if(h>=H+G) {
        const int vh=h-H-G;
        v_out[(size_t(vh)*N+r)*128+int(d)]=bfloat16_t(xv);
        return;
    }
    threadgroup float red[4],vals[128];
    const float s=simd_sum(xv*xv);
    if(lane==0u) red[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv=rsqrt((red[0]+red[1]+red[2]+red[3])/128.0f+float(prm[0]));
    const float nw=h<H?float(qn[d]):float(kn[d]);
    vals[d]=float(bfloat16_t(xv*inv*nw));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_d=d&63u;
    const float freq=pow(float(prm[1]),-float(2u*half_d)/128.0f);
    const float ang=float(pos_arr[0]+r)*freq;
    const float cs=cos(ang),sn=sin(ang);
    const float a=vals[half_d],b=vals[half_d+64u];
    const bfloat16_t rot=bfloat16_t(d<64u?(a*cs-b*sn):(a*sn+b*cs));
    if(h<H) q_out[(size_t(h)*N+r)*128+int(d)]=rot;
    else k_out[(size_t(h-H)*N+r)*128+int(d)]=rot;
)METAL";
    static auto kernel=mx::fast::metal_kernel("tqllm_dflash_qkv_heads",{"qkv","qn","kn","pos_arr","prm"},
                                              {"q_out","k_out","v_out"},src);
    const float prm[2]={eps,theta};
    auto r=kernel({mx::contiguous(qkv),q_norm,k_norm,mx::reshape(mx::astype(pos,mx::int32),{1}),mx::array(prm,{2},mx::float32)},
                  {{1,H,n,128},{1,G,n,128},{1,G,n,128}},{mx::bfloat16,mx::bfloat16,mx::bfloat16},
                  {128,total_heads*n,1},{128,1,1},{{"QT",qkv.dtype()},{"H",H},{"G",G},{"N",n}},
                  std::nullopt,false,mx::Device(mx::Device::gpu));
    return {r[0],r[1],r[2]};
}

std::array<mx::array,3> dflash_qkv_heads(const mx::array& qkv,const mx::array& q_norm,const mx::array& k_norm,
    int H,int G,int pos,float eps,float theta) {
    return dflash_qkv_heads(qkv,q_norm,k_norm,H,G,mx::array(&pos,{1},mx::int32),eps,theta);
}

mx::array dflash_swiglu(const mx::array& gu,int I) {
    const int n=gu.shape(0);
    static const char* src=R"METAL(
    const uint col=thread_position_in_grid.x,r=thread_position_in_grid.y;
    if(col>=uint(I)||r>=uint(N)) return;
    const float g=float(gu[size_t(r)*(2*I)+col]);
    const float u=float(gu[size_t(r)*(2*I)+I+col]);
    const float sg=float(bfloat16_t(g/(1.0f+metal::precise::exp(-g))));
    out[size_t(r)*I+col]=bfloat16_t(sg*u);
)METAL";
    static auto kernel=mx::fast::metal_kernel("tqllm_dflash_swiglu",{"gu"},{"out"},src);
    return kernel({mx::contiguous(gu)},{{n,I}},{mx::bfloat16},
                  {((I+255)/256)*256,n,1},{256,1,1},{{"GT",gu.dtype()},{"N",n},{"I",I}},
                  std::nullopt,false,mx::Device(mx::Device::gpu))[0];
}
}  // namespace tqllm::mlx_backend
