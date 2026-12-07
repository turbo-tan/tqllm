// Volta (sm_70) cuBLAS FP16 Tensor-Core grouped MoE prefill pass (all u4h-family plain formats).
#include "volta_expert.hpp"
#include "volta_iq_formats.cuh"
#include "volta_kq_formats.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace tqllm_cuda::volta {
namespace {

template <class F>
__global__ void __launch_bounds__(256) ex_dequant_slots_k(
    Args a0, Args a1, const int * __restrict__ d_slots, __half * __restrict__ dst_buf,
    int rpe, int cols, int out_stride_rows, int off0, int off1) {
#if TQLLM_VOLTA_BODY
    __shared__ uint4 smem[8][4][33];
    const int nb = cols / 32;
    const int tot_blk = rpe * nb;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_base = int(blockIdx.x) * 256 + warp * 32;
    if (warp_base >= tot_blk) return;
    const int idx = warp_base + lane;
    const bool z = int(blockIdx.z) != 0;
    const Args a = z ? a1 : a0;
    const int row_off = z ? off1 : off0;
    const int sl = __ldg(d_slots + int(blockIdx.y));
    uint4 out[4];
    if (idx < tot_blk) {
        const int r = idx / nb, sb = idx % nb;
        const typename F::Blk blk = F::load(a, sl * rpe + r, sb);
        const Dec w = F::decode(blk, sb);
        const __half2 off = __float2half2_rn(1152.f);
        const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
        uint32_t * h2 = reinterpret_cast<uint32_t *>(out);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c = w.cw[j] ^ 0x80808080u;
            const __half2 sc = j < 4 ? s0 : s1;
            if constexpr (!HasMinTrait<F>::value) {
                h2[2 * j] = h2u(__hmul2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc));
                h2[2 * j + 1] = h2u(__hmul2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc));
            } else {
                h2[2 * j] = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                h2[2 * j + 1] = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
            }
        }
    }
    if (warp_base + 32 <= tot_blk) {
#pragma unroll
        for (int q = 0; q < 4; ++q) smem[warp][q][lane] = out[q];
        __syncwarp();
        uint4 * dst_w = reinterpret_cast<uint4 *>(
            dst_buf + (int64_t(blockIdx.y) * out_stride_rows + row_off) * cols + int64_t(warp_base) * 32);
#pragma unroll
        for (int p = 0; p < 4; ++p)
            dst_w[p * 32 + lane] = smem[warp][lane & 3][p * 8 + (lane >> 2)];
    } else if (idx < tot_blk) {
        const int r = idx / nb, sb = idx % nb;
        uint4 * dst = reinterpret_cast<uint4 *>(
            dst_buf + (int64_t(blockIdx.y) * out_stride_rows + row_off + r) * cols + int64_t(sb) * 32);
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[q] = out[q];
    }
#endif
}

template <class F>
void dq_go(const uint8_t * w0, const void * aux0, const uint8_t * w1, const void * aux1,
           const int * d_slots, __half * dst_buf, int rpe, int cols, int k,
           int out_stride_rows, int off0, int off1, bool pair, cudaStream_t s) {
    const Args a0{w0, aux0, rpe, cols, rpe, nullptr};
    const Args a1{w1, aux1, rpe, cols, rpe, nullptr};
    const int tot_blk = rpe * (cols / 32);
    const dim3 grid(unsigned((tot_blk + 255) / 256), unsigned(k), pair ? 2u : 1u);
    ex_dequant_slots_k<F><<<grid, 256, 0, s>>>(a0, a1, d_slots, dst_buf, rpe, cols, out_stride_rows, off0, off1);
}

bool launch_dequant(int fmt, const uint8_t * w0, const void * aux0, const uint8_t * w1, const void * aux1,
                    const int * d_slots, __half * dst_buf, int rpe, int cols, int k,
                    int out_stride_rows, int off0, int off1, bool pair, cudaStream_t s) {
    switch (fmt) {
        case 0: dq_go<U4h>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 1: dq_go<K4>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 2: dq_go<K3>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 4: dq_go<Iq3s>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 5: dq_go<Iq3x>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 6: dq_go<K5>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 7: dq_go<K6>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 10: dq_go<Iq2s>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 13: dq_go<Iq4x>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 14: dq_go<Iq4l>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 15: dq_go<I8h>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        case 18: dq_go<Q8e>(w0, aux0, w1, aux1, d_slots, dst_buf, rpe, cols, k, out_stride_rows, off0, off1, pair, s); return true;
        default: return false;
    }
}

__global__ void ex_gather_x_k(const __half * __restrict__ xr, const int * __restrict__ groups, int cap, int topk,
                              const int * __restrict__ d_slots, const int * __restrict__ d_offs,
                              const int * __restrict__ d_cnts, __half * __restrict__ X_g, int h) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x), c = __ldg(d_cnts + ei);
    if (t >= volta_tile_cols(c)) return;
    uint4 * dst = reinterpret_cast<uint4 *>(X_g + int64_t(__ldg(d_offs + ei) + t) * h);
    if (t >= c) {  // a padded column of the expert's last tile reads zeros
        for (int i = int(threadIdx.x); i < h / 8; i += int(blockDim.x)) dst[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int a = __ldg(groups + int64_t(__ldg(d_slots + ei)) * cap + t);
    const int tok = a / topk;
    const uint4 * src = reinterpret_cast<const uint4 *>(xr + int64_t(tok) * h);
    for (int i = int(threadIdx.x); i < h / 8; i += int(blockDim.x)) dst[i] = __ldg(src + i);
}

__global__ void ex_swiglu_h_k(const __half * __restrict__ Y_gu, const int * __restrict__ d_offs,
                              const int * __restrict__ d_cnts, __half * __restrict__ X_dn, int ff) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x), c = __ldg(d_cnts + ei);
    if (t >= volta_tile_cols(c)) return;
    const int row = __ldg(d_offs + ei) + t;
    const __half2 * g2 = reinterpret_cast<const __half2 *>(Y_gu + int64_t(row) * 2 * ff);
    const __half2 * u2 = g2 + ff / 2;
    __half2 * o2 = reinterpret_cast<__half2 *>(X_dn + int64_t(row) * ff);
    if (t >= c) {
        for (int i = int(threadIdx.x); i < ff / 2; i += int(blockDim.x)) o2[i] = __floats2half2_rn(0.f, 0.f);
        return;
    }
    for (int i = int(threadIdx.x); i < ff / 2; i += int(blockDim.x)) {
        const float2 gv = __half22float2(__ldg(g2 + i));
        const float2 uv = __half22float2(__ldg(u2 + i));
        o2[i] = __floats2half2_rn((gv.x / (1.f + expf(-gv.x))) * uv.x,
                                   (gv.y / (1.f + expf(-gv.y))) * uv.y);
    }
}

__global__ void ex_scatter_bf16_k(const __half * __restrict__ Y_dn, const int * __restrict__ groups, int cap,
                                  const int * __restrict__ d_slots, const int * __restrict__ d_offs,
                                  const int * __restrict__ d_cnts, __nv_bfloat16 * __restrict__ ed, int h) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x);
    if (t >= __ldg(d_cnts + ei)) return;
    const int a = __ldg(groups + int64_t(__ldg(d_slots + ei)) * cap + t);
    const uint4 * src = reinterpret_cast<const uint4 *>(Y_dn + int64_t(__ldg(d_offs + ei) + t) * h);
    uint4 * dst = reinterpret_cast<uint4 *>(ed + int64_t(a) * h);
    for (int i = int(threadIdx.x); i < h / 8; i += int(blockDim.x)) {
        const uint4 v = __ldg(src + i);
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&v);
        uint4 out;
        __nv_bfloat162 * b2 = reinterpret_cast<__nv_bfloat162 *>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            b2[j] = __floats2bfloat162_rn(f.x, f.y);
        }
        dst[i] = out;
    }
}

bool fmt_cols_ok(int fmt, int cols) {
    if (cols <= 0 || cols % 32) return false;
    if (fmt == 0 || fmt == 14 || fmt == 15 || fmt == 18) return true;
    return ex_supported(fmt) && cols % 256 == 0;
}

inline size_t align256(size_t b) { return (b + 255) & ~size_t(255); }

}  // namespace

// One GEMM shape for every call (volta_expert.hpp): the old pass bucketed a pass's experts by token count and ran each
// bucket at its largest count, so the cuBLAS kernel (and its split-K) followed the experts sharing the pass and --exact on
// text changed with what the banks held (V100, 9.3K prompt: 45 or 47 tokens by request history).
bool ex_volta_prefill_pass(void * cublas_handle,
                           int fg, const uint8_t * wg, const void * auxg,
                           int fu, const uint8_t * wu, const void * auxu,
                           int fd, const uint8_t * wd, const void * auxd,
                           const __half * xr, __nv_bfloat16 * ed,
                           int ff, int h, int topk,
                           const int * counts_host, const int * groups_dev, int cap, int W, cudaStream_t s) {
    if (!cublas_handle || !wg || !wu || !wd || !xr || !ed || !counts_host || !groups_dev) return false;
    if (!fmt_cols_ok(fg, h) || !fmt_cols_ok(fu, h) || !fmt_cols_ok(fd, ff)) return false;
    if (ff <= 0 || h <= 0 || ff % 8 || h % 8 || W <= 0 || cap < 1 || topk <= 0) return false;
    constexpr int NT = kVoltaTileN, BC = kVoltaBatch;

    std::vector<int> act;
    act.reserve(size_t(W));
    for (int sl = 0; sl < W; ++sl) if (counts_host[sl] > 0) act.push_back(sl);
    if (act.empty()) return true;

    int B = 0, k_max = 0, max_cols = 0, max_tiles = 0;
    char * dev_buf = nullptr;
    size_t off_xdn = 0, off_io = 0, off_scr = 0, off_meta = 0, off_ptrs = 0;
    for (int try_b : {32, 16, 8, 4}) {
        int cols_max = 0;
        for (size_t c0 = 0; c0 < act.size(); c0 += size_t(try_b)) {
            int cols = 0;
            for (size_t i = c0; i < std::min(act.size(), c0 + size_t(try_b)); ++i) cols += volta_tile_cols(counts_host[act[i]]);
            cols_max = std::max(cols_max, cols);
        }
        const int km = std::min<int>(try_b, int(act.size()));
        const int tiles = (cols_max / NT + BC - 1) / BC * BC;
        const size_t w_bytes = std::max(size_t(km) * 2 * size_t(ff) * h, size_t(km) * size_t(h) * ff) * sizeof(__half);
        const size_t xdn_bytes = size_t(cols_max) * size_t(ff) * sizeof(__half);
        const size_t io_bytes = size_t(cols_max) * (size_t(h) + size_t(2 * ff)) * sizeof(__half);
        const size_t scr_bytes = size_t(NT) * size_t(std::max(2 * ff, h)) * sizeof(__half);
        off_xdn = align256(w_bytes);
        off_io = align256(off_xdn + xdn_bytes);
        off_scr = align256(off_io + io_bytes);
        off_meta = align256(off_scr + scr_bytes);
        off_ptrs = align256(off_meta + size_t(3 * km) * sizeof(int));
        const size_t tot_bytes = off_ptrs + size_t(6 * tiles) * sizeof(void *);
        if (cudaMallocAsync(&dev_buf, tot_bytes, s) == cudaSuccess) {
            B = try_b; k_max = km; max_cols = cols_max; max_tiles = tiles;
            break;
        }
        (void) cudaGetLastError();
    }
    if (!B) return false;

    static std::mutex pin_mu;
    const std::lock_guard<std::mutex> lk(pin_mu);
    constexpr int kPinSlots = 8;
    struct Pin {
        int * meta[kPinSlots] = {};
        void ** ptrs[kPinSlots] = {};
        cudaEvent_t done[kPinSlots] = {};
        int meta_cap = 0, ptr_cap = 0;
        void grow(int need_meta, int need_ptrs) {
            if (need_meta <= meta_cap && need_ptrs <= ptr_cap) return;
            for (int i = 0; i < kPinSlots; ++i) if (done[i]) cudaEventSynchronize(done[i]);
            if (need_meta > meta_cap) {
                for (int i = 0; i < kPinSlots; ++i) { if (meta[i]) cudaFreeHost(meta[i]); cudaHostAlloc(&meta[i], size_t(need_meta) * sizeof(int), cudaHostAllocDefault); }
                meta_cap = need_meta;
            }
            if (need_ptrs > ptr_cap) {
                for (int i = 0; i < kPinSlots; ++i) { if (ptrs[i]) cudaFreeHost(ptrs[i]); cudaHostAlloc(&ptrs[i], size_t(need_ptrs) * sizeof(void *), cudaHostAllocDefault); }
                ptr_cap = need_ptrs;
            }
            for (int i = 0; i < kPinSlots; ++i) if (!done[i]) cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming);
        }
        ~Pin() {
            for (int i = 0; i < kPinSlots; ++i) {
                if (meta[i]) cudaFreeHost(meta[i]);
                if (ptrs[i]) cudaFreeHost(ptrs[i]);
                if (done[i]) cudaEventDestroy(done[i]);
            }
        }
    };
    static Pin pin;
    pin.grow(3 * std::max(k_max, 32), 6 * std::max(max_tiles, 64));

    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(handle, s);
    __half * W_buf = reinterpret_cast<__half *>(dev_buf);
    __half * X_dn = reinterpret_cast<__half *>(dev_buf + off_xdn);
    __half * X_g = reinterpret_cast<__half *>(dev_buf + off_io);
    __half * Y_gu = X_g + size_t(max_cols) * size_t(h);
    __half * Y_dn = X_g;
    __half * scratch = reinterpret_cast<__half *>(dev_buf + off_scr);
    int * d_meta = reinterpret_cast<int *>(dev_buf + off_meta);
    const void ** d_ptrs = reinterpret_cast<const void **>(dev_buf + off_ptrs);
    int * d_slots = d_meta, * d_offs = d_meta + k_max, * d_cnts = d_meta + 2 * k_max;
    const void ** dA_gu = d_ptrs, ** dB_gu = d_ptrs + max_tiles;
    void ** dC_gu = const_cast<void **>(d_ptrs + 2 * max_tiles);
    const void ** dA_dn = d_ptrs + 3 * max_tiles, ** dB_dn = d_ptrs + 4 * max_tiles;
    void ** dC_dn = const_cast<void **>(d_ptrs + 5 * max_tiles);
    const float alpha = 1.f, beta = 0.f;

    int ci = 0;
    for (size_t c0 = 0; c0 < act.size(); c0 += size_t(B), ++ci) {
        const int pb = ci % kPinSlots;
        cudaEventSynchronize(pin.done[pb]);
        const int k = int(std::min<size_t>(size_t(B), act.size() - c0));
        int * h_slots = pin.meta[pb], * h_offs = pin.meta[pb] + k_max, * h_cnts = pin.meta[pb] + 2 * k_max;
        void ** hp = pin.ptrs[pb];
        int off = 0, max_c = 0, nt = 0;
        for (int i = 0; i < k; ++i) {
            const int sl = act[c0 + size_t(i)], c = counts_host[sl];
            h_slots[i] = sl; h_offs[i] = off; h_cnts[i] = c; max_c = std::max(max_c, c);
            for (int t = 0; t < c; t += NT, ++nt) {
                const int col = off + t;
                hp[nt] = W_buf + int64_t(i) * 2 * ff * h;
                hp[max_tiles + nt] = X_g + int64_t(col) * h;
                hp[2 * max_tiles + nt] = Y_gu + int64_t(col) * 2 * ff;
                hp[3 * max_tiles + nt] = W_buf + int64_t(i) * h * ff;
                hp[4 * max_tiles + nt] = X_dn + int64_t(col) * ff;
                hp[5 * max_tiles + nt] = Y_dn + int64_t(col) * h;
            }
            off += volta_tile_cols(c);
        }
        const int nt_pad = (nt + BC - 1) / BC * BC;
        for (int t = nt; t < nt_pad; ++t) {  // dummy tiles: real inputs, outputs into scratch
            hp[t] = W_buf; hp[max_tiles + t] = X_g; hp[2 * max_tiles + t] = scratch;
            hp[3 * max_tiles + t] = W_buf; hp[4 * max_tiles + t] = X_dn; hp[5 * max_tiles + t] = scratch;
        }
        cudaMemcpyAsync(d_meta, pin.meta[pb], size_t(3 * k_max) * sizeof(int), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_ptrs, pin.ptrs[pb], size_t(6 * max_tiles) * sizeof(void *), cudaMemcpyHostToDevice, s);
        cudaEventRecord(pin.done[pb], s);

        if (fg == fu) {
            launch_dequant(fg, wg, auxg, wu, auxu, d_slots, W_buf, ff, h, k, 2 * ff, 0, ff, true, s);
        } else {
            launch_dequant(fg, wg, auxg, nullptr, nullptr, d_slots, W_buf, ff, h, k, 2 * ff, 0, 0, false, s);
            launch_dequant(fu, wu, auxu, nullptr, nullptr, d_slots, W_buf, ff, h, k, 2 * ff, ff, 0, false, s);
        }
        ex_gather_x_k<<<dim3(unsigned(volta_tile_cols(max_c)), unsigned(k)), 128, 0, s>>>(xr, groups_dev, cap, topk, d_slots, d_offs, d_cnts, X_g, h);
        for (int t = 0; t < nt_pad; t += BC)
            cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, NT, h, &alpha,
                                dA_gu + t, CUDA_R_16F, h, dB_gu + t, CUDA_R_16F, h, &beta,
                                dC_gu + t, CUDA_R_16F, 2 * ff, BC,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const int sw_thr = std::min(256, std::max(32, ff / 2));
        ex_swiglu_h_k<<<dim3(unsigned(volta_tile_cols(max_c)), unsigned(k)), unsigned(sw_thr), 0, s>>>(Y_gu, d_offs, d_cnts, X_dn, ff);
        launch_dequant(fd, wd, auxd, nullptr, nullptr, d_slots, W_buf, h, ff, k, h, 0, 0, false, s);
        for (int t = 0; t < nt_pad; t += BC)
            cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, h, NT, ff, &alpha,
                                dA_dn + t, CUDA_R_16F, ff, dB_dn + t, CUDA_R_16F, ff, &beta,
                                dC_dn + t, CUDA_R_16F, h, BC,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        ex_scatter_bf16_k<<<dim3(unsigned(max_c), unsigned(k)), 256, 0, s>>>(Y_dn, groups_dev, cap, d_slots, d_offs, d_cnts, ed, h);
    }
    cudaFreeAsync(dev_buf, s);
    return true;
}

}  // namespace tqllm_cuda::volta
