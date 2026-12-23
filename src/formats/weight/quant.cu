#include "quant_u4h.cuh"

namespace {

#include "quant_misc.inc"
} // namespace

namespace tqllm_cuda {

void u4h_family_gemm(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    if (!tqllm::has_mma_m16n8()) {  // no tensor-core GEMM on Volta (has_gemm() is false there): the SIMT matvec, 8 columns per pass
        volta::kq_gemv(fmt, w, aux, xh, y, rows, k, ncols, s, ldy);
        return;
    }
    switch (fmt) {
        case 0: u4h_gemm_launch<0>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 1: u4h_gemm_launch<1>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 2: u4h_gemm_launch<2>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 4: u4h_gemm_launch<4>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 5: u4h_gemm_launch<5>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 6: u4h_gemm_launch<6>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 7: u4h_gemm_launch<7>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 8: u4h_gemm_launch<8>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 9: u4h_gemm_launch<9>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 10: u4h_gemm_launch<10>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 11: u4h_gemm_launch<11>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 12: u4h_gemm_launch<12>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 13: u4h_gemm_launch<13>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 14: u4h_gemm_launch<14>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 15: u4h_gemm_launch<15>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 16: u4h_gemm_launch<16>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 17: u4h_gemm_launch<17>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 18: u4h_gemm_launch<18>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 19: u4h_gemm_launch<19>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 20: u4h_gemm_launch<20>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        default: throw std::invalid_argument("u4h_family_gemm: unknown format");
    }
}
// Same, F32 output (prefill projections that feed F32 activations); false: format without a GEMM kernel.
bool u4h_family_gemm_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    if (!tqllm::has_mma_m16n8()) return false;
    switch (fmt) {
        case 0: u4h_gemm_launch<0, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 1: u4h_gemm_launch<1, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 2: u4h_gemm_launch<2, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 4: u4h_gemm_launch<4, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 5: u4h_gemm_launch<5, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 6: u4h_gemm_launch<6, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 7: u4h_gemm_launch<7, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 8: u4h_gemm_launch<8, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 9: u4h_gemm_launch<9, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 10: u4h_gemm_launch<10, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 11: u4h_gemm_launch<11, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 12: u4h_gemm_launch<12, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 13: u4h_gemm_launch<13, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 14: u4h_gemm_launch<14, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 15: u4h_gemm_launch<15, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 16: u4h_gemm_launch<16, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 17: u4h_gemm_launch<17, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 18: u4h_gemm_launch<18, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 19: u4h_gemm_launch<19, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 20: u4h_gemm_launch<20, float>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        default: return false;
    }
    return true;
}

// One thread per element of one IQ3_S row (raw GGUF layout: 110 bytes per 256 weights).
// Block: d(FP16,0:2) | qs[64](2:66) | qh[8](66:74) | signs[32](74:106) | scales[4](106:110).
// Decode mirrors the proven iq3_dequant_h_k path: value = db * (iq3_code(grid, signs) - 16),
// db = d * (1 + 2 * scale_nibble).  Dual-mode: dtok==nullptr -> single row; else multi-token.
__global__ void iq3s_row_k(const uint8_t * w, int row, __nv_bfloat16 * y, int k, const uint32_t * dtok = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    if (dtok) {  // multi-token: blockIdx.y selects the token, id read on the device
        row = int(dtok[blockIdx.y]);
        y += int64_t(blockIdx.y) * k;
    }
    const int nblk = k / 256;
    const int b = i / 256, e = i % 256;
    const int ib = e / 32, wi = (e % 32) / 4, j = e % 4;
    const uint8_t * blk = w + (int64_t(row) * nblk + b) * 110;
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));  // offset 0: 2-byte aligned (110 % 2 == 0)
    const uint32_t qs_byte = blk[2 + ib * 8 + wi];
    const uint32_t qh_bit  = (blk[66 + ib] >> wi) & 1u;
    // signs word assembled from bytes: raw GGUF blocks are 110-byte-strided, so blk+74+4*ib is
    // NOT 4-byte aligned - a uint32_t load here would fault. Byte loads are always safe.
    const uint32_t sg = uint32_t(blk[74 + ib * 4]) | (uint32_t(blk[75 + ib * 4]) << 8) |
                        (uint32_t(blk[76 + ib * 4]) << 16) | (uint32_t(blk[77 + ib * 4]) << 24);
    const uint32_t sc_nib  = (blk[106 + ib / 2] >> (4 * (ib % 2))) & 0xFu;
    const float db = d * float(1 + 2 * sc_nib);
    const uint32_t c = iq3_code(iq3s_grid_d[qs_byte | (qh_bit << 8)], (sg >> (4 * wi)) & 0xFu);
    const int code = int((c >> (8 * j)) & 0xFFu) - 16;
    y[i] = __float2bfloat16_rn(db * float(code));
}

void iq3s_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t s) {
    iq3s_row_k<<<(k + 255) / 256, 256, 0, s>>>(static_cast<const uint8_t *>(w), row, y, k);
}

// One thread per element of one IQ4_XS row (raw GGUF layout: 136 bytes per 256 weights), for token-embedding
// lookups of llama.cpp IQ4_XS GGUFs. Block: d(FP16,0:2) | scales_h(u16,2:4) | scales_l[4](4:8) | qs[128](8:136).
// Mirrors dequantize_host iq4xs (formats/weight/dequant.cpp): element e of sub-block ib = e / 32 is
// d * (ls - 32) * kvalues_iq4nl[nibble], low nibble of qs[16 * ib + e % 16] for e % 32 < 16, high nibble otherwise.
// Dual-mode like iq3s_row_k: dtok == nullptr -> single row; else multi-token, blockIdx.y selects the token.
__constant__ int8_t iq4xs_embed_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__global__ void iq4xs_row_k(const uint8_t * w, int row, __nv_bfloat16 * y, int k, const uint32_t * dtok = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    if (dtok) {
        row = int(dtok[blockIdx.y]);
        y += int64_t(blockIdx.y) * k;
    }
    const int nblk = k / 256;
    const int b = i / 256, e = i % 256, ib = e / 32, l = e % 32;
    const uint8_t * blk = w + (int64_t(row) * nblk + b) * 136;  // 136 % 2 == 0: the FP16 / u16 loads below are aligned
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));
    const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
    const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | int(((sh >> (2 * ib)) & 3u) << 4);
    const uint8_t q = blk[8 + ib * 16 + (l % 16)];
    const int nib = l < 16 ? (q & 0xf) : (q >> 4);
    y[i] = __float2bfloat16_rn(d * float(ls - 32) * float(iq4xs_embed_kv[nib]));
}

void iq4xs_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t s) {
    iq4xs_row_k<<<(k + 255) / 256, 256, 0, s>>>(static_cast<const uint8_t *>(w), row, y, k);
}

void embed_multi_iq4xs(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    iq4xs_row_k<<<dim3((k + 255) / 256, n), 256, 0, s>>>(static_cast<const uint8_t *>(w), 0, y, k, dtok);
}

// ---- W4A16 models: u4h weights take un-rotated FP16 activations ----
__global__ void norm_h_k(const __nv_bfloat16 * x, const float * w, const float * partial, int nparts, float eps,
                         __half * xh, int k) {
    __shared__ float inv_s;
    const int n = blockIdx.y;
    if (threadIdx.x < 32) {
        float t = 0.f;
        for (int i = threadIdx.x; i < nparts; i += 32) t += partial[n * nparts + i];
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) inv_s = rsqrtf(t / k + eps);
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= k) return;
    const int64_t o = int64_t(n) * k + i;
    xh[o] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(__bfloat162float(x[o]) * inv_s * w[i])));
}

// u4h group of 16 (8 bytes: element 4u + j = byte (u / 2) * 4 + j, nibble u % 2), (scale, min) per 32 -> FP16
__global__ void u4h_dequant_h_k(const uint8_t * w4, const __half2 * sm, __half * out, int64_t ngroups) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const uint2 raw = reinterpret_cast<const uint2 *>(w4)[g];
    const uint8_t * b = reinterpret_cast<const uint8_t *>(&raw);
    const __half2 s = sm[g / 2];
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = (b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF;
        v[e] = __hfma(__int2half_rn(q), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

// i8h: int8 + FP16 scale per 16 -> FP16 (prefill dequant). One thread per 16-weight group.
__global__ void i8h_dequant_h_k(const int8_t * w8, const __half * sc, __half * out, int64_t ngroups) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int4 raw = reinterpret_cast<const int4 *>(w8)[g];
    const int8_t * q = reinterpret_cast<const int8_t *>(&raw);
    const __half s = sc[g];
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] = __hmul(__int2half_rn(q[e]), s);
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

template <bool Q8E = false>
__global__ void i8h_tiled_dequant_h_k(const uint8_t * w8, const __half * sc, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int nh = k / 16, r = int(g / nh), gh = int(g % nh), s = gh >> 1;
    const int4 raw = *reinterpret_cast<const int4 *>(w8 + u4h_block_off(r, s, k / 32, 32, true) + (gh & 1) * 16);
    const int8_t * q = reinterpret_cast<const int8_t *>(&raw);
    const __half scv = sc[Q8E ? (g >> 1) : g];
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] = __hmul(__int2half_rn(q[e]), scv);
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

__global__ void iq3x_dequant_h_k(const uint8_t * w3, const uint8_t * rec, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int64_t blk = g / 2, row = blk / (k / 32);
    const int sblk = int(blk % (k / 32)), h = int(g % 2);
    const auto * wp = reinterpret_cast<const uint32_t *>(w3 + blk * 12);
    const uint32_t q = wp[h], a = wp[2];
    const __half2 s = iq3x_sm(rec + (row * (k / 256) + sblk / 8) * 4, a);
    __align__(16) __half v[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t c = iq3x_code(iq3xxs_grid_d[(q >> (8 * u)) & 0xFF], iq3x_signs(a, 4 * h + u));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * u + j] = __hfma(__int2half_rn(int((c >> (8 * j)) & 0xFF)), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

__global__ void iq3_dequant_h_k(const uint8_t * w3, const uint8_t * rec, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // one 16-weight group
    if (g >= ngroups) return;
    const int64_t blk = g / 2, row = blk / (k / 32);
    const int sblk = int(blk % (k / 32)), h = int(g % 2);
    const auto * wp = reinterpret_cast<const uint32_t *>(w3 + blk * 12);
    const uint8_t * rc = rec + (row * (k / 256) + sblk / 8) * 16;
    const __half2 s = iq3_sm(rc, sblk % 8);
    const uint32_t q = wp[h], sg = wp[2], qh = rc[2 + sblk % 8];
    __align__(16) __half v[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int w = 4 * h + u;
        const uint32_t c = iq3_code(iq3s_grid_d[((q >> (8 * u)) & 0xFF) | (((qh >> w) & 1) << 8)], (sg >> (4 * w)) & 0xF);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * u + j] = __hfma(__int2half_rn(int((c >> (8 * j)) & 0xFF)), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

__global__ void k3_dequant_h_k(const uint8_t * w3, const uint8_t * kr, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // one 16-weight group
    if (g >= ngroups) return;
    const int64_t blk = g / 2, row = blk / (k / 32);
    const int sblk = int(blk % (k / 32)), h = int(g % 2);
    const auto * wp = reinterpret_cast<const uint32_t *>(w3 + blk * 12);
    const uint32_t L = wp[h], H = wp[2];
    const uint8_t * rc = kr + (row * (k / 256) + sblk / 8) * 20;
    const float sc = __half2float(*reinterpret_cast<const __half *>(rc + 16)) * float(int8_t(rc[(sblk % 8) * 2 + h]));
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = int(((L >> (8 * j + 2 * u)) & 3) | (((H >> (8 * j + u + 4 * h)) & 1) << 2));
        v[e] = __float2half_rn(sc * float(q - 4));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

__global__ void k4_dequant_h_k(const uint8_t * w4, const uint8_t * kh, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const uint2 raw = reinterpret_cast<const uint2 *>(w4)[g];
    const uint8_t * b = reinterpret_cast<const uint8_t *>(&raw);
    const int64_t blk = g / 2, row = blk / (k / 32);
    const int sblk = int(blk % (k / 32));
    const __half2 s = k4_sm(kh + (row * (k / 256) + sblk / 8) * 16, sblk % 8);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = (b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF;
        v[e] = __hfma(__int2half_rn(q), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

__global__ void embed_multi_bf16_k(const __nv_bfloat16 * w, const uint32_t * dtok, __nv_bfloat16 * y, int k) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) y[int64_t(n) * k + i] = w[int64_t(dtok[n]) * k + i];
}
constexpr int kEmbedGridY = 65535;

__global__ void embed_multi_q8_0_k(const uint8_t * w, const uint32_t * dtok, __nv_bfloat16 * y, int k) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const uint8_t * blk = w + (int64_t(dtok[n]) * (k / 32) + i / 32) * 34;
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));
    y[int64_t(n) * k + i] = __float2bfloat16_rn(d * float(reinterpret_cast<const int8_t *>(blk + 2)[i % 32]));
}

// Q4_K rows (144-byte blocks: d, dmin, scales[12], qs[128]) as in src/formats/weight/dequant.cpp q4k: element i of a block is the low
// (i % 64 < 32) or high nibble of qs[32 * (i / 64) + i % 32], sub-block j = i / 32 with its 6-bit scale and min
__global__ void embed_multi_q4k_k(const uint8_t * w, const uint32_t * dtok, __nv_bfloat16 * y, int k) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const uint8_t * blk = w + (int64_t(dtok[n]) * (k / 256) + i / 256) * 144;
    const int e = i % 256, j = e / 32, l = e % 32;
    const uint8_t * sc = blk + 4;
    int s, m;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const uint8_t q = blk[16 + 32 * (e / 64) + l];
    const float d = __half2float(reinterpret_cast<const __half *>(blk)[0]);
    const float dmin = __half2float(reinterpret_cast<const __half *>(blk)[1]);
    y[int64_t(n) * k + i] = __float2bfloat16_rn(d * float(s) * float((e % 64) < 32 ? (q & 0xF) : (q >> 4)) - dmin * float(m));
}

// Q3_K rows (110-byte blocks, layout as src/formats/weight/dequant.cpp q3k): 6-bit scale s of 16 = low nibble of byte s % 4 (+4 for
// s / 4 odd; high nibble for s / 4 >= 2) | 2 bits of byte 8 + s % 4 at 2 * (s / 4), minus 32
__global__ void embed_multi_q3k_k(const uint8_t * w, const uint32_t * dtok, __nv_bfloat16 * y, int k) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const uint8_t * blk = w + (int64_t(dtok[n]) * (k / 256) + i / 256) * 110;
    const int e = i % 256, h = e / 128, j = (e % 128) / 32, l = e % 32, si = 8 * h + 2 * j + (l >= 16);
    const int g = si / 4, b = si % 4;
    const uint8_t * raw = blk + 96;
    const int lo = (g % 2 ? raw[4 + b] : raw[b]) >> (g >= 2 ? 4 : 0) & 0xF;
    const int sc = (lo | (((raw[8 + b] >> (2 * g)) & 3) << 4)) - 32;
    const int q = ((blk[32 + 32 * h + l] >> (2 * j)) & 3) - ((blk[l] >> (4 * h + j)) & 1 ? 0 : 4);
    const float d = __half2float(*reinterpret_cast<const __half *>(blk + 108));
    y[int64_t(n) * k + i] = __float2bfloat16_rn(d * float(sc) * float(q));
}
void embed_multi_q3k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += kEmbedGridY)  // grid y = token, at most 65,535 per launch
        embed_multi_q3k_k<<<dim3((k + 255) / 256, std::min(kEmbedGridY, n - t0)), 256, 0, s>>>(static_cast<const uint8_t *>(w), dtok + t0, y + int64_t(t0) * k, k);
}

void embed_multi_q4k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += kEmbedGridY)  // grid y = token, at most 65,535 per launch
        embed_multi_q4k_k<<<dim3((k + 255) / 256, std::min(kEmbedGridY, n - t0)), 256, 0, s>>>(static_cast<const uint8_t *>(w), dtok + t0, y + int64_t(t0) * k, k);
}

// Q5_K rows (176-byte blocks: d, dmin, scales[12], qh[32], qs[128]) as in q5k_to_i8_k / src/formats/weight/dequant.cpp q5k:
// 5-bit value = low/high nibble of qs[32 * (j / 2) + l] plus the qh[l] bit of sub-block j; affine with per-
// sub-block scale (s) and min (m), value = d * s * c - dmin * m
__global__ void embed_multi_q5k_k(const uint8_t * w, const uint32_t * dtok, __nv_bfloat16 * y, int k) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const uint8_t * blk = w + (int64_t(dtok[n]) * (k / 256) + i / 256) * 176;
    const int e = i % 256, j = e / 32, l = e % 32;
    const uint8_t * sc = blk + 4;
    int s, m;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const int q = blk[48 + 32 * (j / 2) + l];
    const int c = (j & 1 ? q >> 4 : q & 0xF) + ((blk[16 + l] >> j) & 1) * 16;
    const float d = __half2float(reinterpret_cast<const __half *>(blk)[0]);
    const float dmin = __half2float(reinterpret_cast<const __half *>(blk)[1]);
    y[int64_t(n) * k + i] = __float2bfloat16_rn(d * float(s) * float(c) - dmin * float(m));
}
void embed_multi_q5k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += kEmbedGridY)  // grid y = token, at most 65,535 per launch
        embed_multi_q5k_k<<<dim3((k + 255) / 256, std::min(kEmbedGridY, n - t0)), 256, 0, s>>>(static_cast<const uint8_t *>(w), dtok + t0, y + int64_t(t0) * k, k);
}

void norm_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k, int ncols,
            cudaStream_t s) {
    norm_h_k<<<dim3((k + 255) / 256, ncols), 256, 0, s>>>(x, w, partial, (k + 255) / 256, eps, xh, k);
}

void i8h_dequant_h(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    i8h_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w8, sc, out, ng);
}

void iq3x_dequant_h(const uint8_t * w3, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    iq3x_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w3, rec, out, ng, k);
}

void iq3_dequant_h(const uint8_t * w3, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    iq3_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w3, rec, out, ng, k);
}

void k3_dequant_h(const uint8_t * w3, const uint8_t * kr, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    k3_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w3, kr, out, ng, k);
}

// udq_dequant_h moved to quant_u4h_iq2.cu to stay under build launch budget
// k6: per 32 weights 16 nibble bytes (k4 order) + 2 words of 2-bit highs; 20-byte record (16 int8 scales, d) per 256
__global__ void k6_dequant_h_k(const uint8_t * w6, const uint8_t * kr, __half * out, int64_t ngroups, int k, bool tiled = false) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int64_t blk = g / 2;
    const int h = int(g % 2);
    const int64_t row = blk / (k / 32);
    const int sblk = int(blk % (k / 32));
    const int64_t at = u4h_block_off(int(row), sblk, k / 32, 24, tiled);
    const uint8_t * b = w6 + at + h * 8;
    const uint32_t hi = *reinterpret_cast<const uint32_t *>(w6 + at + 16 + 4 * h);
    const uint8_t * rc = kr + (row * (k / 256) + sblk / 8) * 20;
    const float f = __half2float(*reinterpret_cast<const __half *>(rc + 16)) * float(int8_t(rc[(sblk % 8) * 2 + h]));
    const __half sc = __float2half_rn(f), mn = __float2half_rn(-32.f * f);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = ((b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF) | int(((hi >> (2 * e)) & 3) << 4);
        v[e] = __hfma(__int2half_rn(q), sc, mn);
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void k6_dequant_h(const uint8_t * w6, const uint8_t * kr, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    k6_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w6, kr, out, ng, k);
}

// Single-pass direct K6T (tiled Q6_K) -> INT8 + per-row amax/127 scale (avoids multi-slab FP16 HBM roundtrips).
__global__ void __launch_bounds__(256) k6t_dequant_i8_k(
        const uint8_t * __restrict__ w6, const uint8_t * __restrict__ kr,
        int8_t * __restrict__ w8, float * __restrict__ row_scale, int k) {
    const int row = int(blockIdx.x);
    const int tx = int(threadIdx.x);
    const int ng_row = k >> 4;  // <= 256
    float vf[16];
    float m = 0.f;
    if (tx < ng_row) {
        const int sblk = tx >> 1;
        const int h = tx & 1;
        const int64_t at = u4h_block_off(row, sblk, k >> 5, 24, true);
        const uint8_t * b = w6 + at + h * 8;
        const uint32_t hi = *reinterpret_cast<const uint32_t *>(w6 + at + 16 + 4 * h);
        const uint8_t * rc = kr + (size_t(row) * size_t(k >> 8) + size_t(sblk >> 3)) * 20u;
        const float f = __half2float(*reinterpret_cast<const __half *>(rc + 16)) * float(int8_t(rc[(sblk & 7) * 2 + h]));
        const __half sc = __float2half_rn(f), mn = __float2half_rn(-32.f * f);
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int u = e >> 2, j = e & 3;
            const int q = ((b[(u >> 1) * 4 + j] >> ((u & 1) * 4)) & 0xF) | int(((hi >> (2 * e)) & 3) << 4);
            const float val = __half2float(__hfma(__int2half_rn(q), sc, mn));
            vf[e] = val;
            m = fmaxf(m, fabsf(val));
        }
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tx & 31) == 0) red[tx >> 5] = m;
    __syncthreads();
    if (tx < 32) {
        m = tx < 8 ? red[tx] : 0.f;
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tx == 0) red[0] = m;
    }
    __syncthreads();
    const float sc_row = red[0] > 0.f ? red[0] / 127.f : 1.f;
    const float inv = 1.f / sc_row;
    if (tx == 0) row_scale[row] = sc_row;
    if (tx < ng_row) {
        __align__(16) int8_t q8[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            q8[e] = int8_t(__float2int_rn(fminf(fmaxf(vf[e] * inv, -127.f), 127.f)));
        }
        *reinterpret_cast<uint4 *>(w8 + size_t(row) * size_t(k) + size_t(tx) * 16u) =
            *reinterpret_cast<const uint4 *>(q8);
    }
}

__global__ void __launch_bounds__(256) k6t_dequant_i8_wide_k(
        const uint8_t * __restrict__ w6, const uint8_t * __restrict__ kr,
        int8_t * __restrict__ w8, float * __restrict__ row_scale, int k) {
    const int row = int(blockIdx.x);
    const int tx = int(threadIdx.x);
    const int ng_row = k >> 4;
    auto decode_g = [&](int g_col, float (&vf)[16]) -> float {
        const int sblk = g_col >> 1;
        const int h = g_col & 1;
        const int64_t at = u4h_block_off(row, sblk, k >> 5, 24, true);
        const uint8_t * b = w6 + at + h * 8;
        const uint32_t hi = *reinterpret_cast<const uint32_t *>(w6 + at + 16 + 4 * h);
        const uint8_t * rc = kr + (size_t(row) * size_t(k >> 8) + size_t(sblk >> 3)) * 20u;
        const float f = __half2float(*reinterpret_cast<const __half *>(rc + 16)) * float(int8_t(rc[(sblk & 7) * 2 + h]));
        const __half sc = __float2half_rn(f), mn = __float2half_rn(-32.f * f);
        float lm = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int u = e >> 2, j = e & 3;
            const int q = ((b[(u >> 1) * 4 + j] >> ((u & 1) * 4)) & 0xF) | int(((hi >> (2 * e)) & 3) << 4);
            const float val = __half2float(__hfma(__int2half_rn(q), sc, mn));
            vf[e] = val;
            lm = fmaxf(lm, fabsf(val));
        }
        return lm;
    };
    float m = 0.f;
    for (int g = tx; g < ng_row; g += 256) {
        float vf[16];
        m = fmaxf(m, decode_g(g, vf));
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tx & 31) == 0) red[tx >> 5] = m;
    __syncthreads();
    if (tx < 32) {
        m = tx < 8 ? red[tx] : 0.f;
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tx == 0) red[0] = m;
    }
    __syncthreads();
    const float sc_row = red[0] > 0.f ? red[0] / 127.f : 1.f;
    const float inv = 1.f / sc_row;
    if (tx == 0) row_scale[row] = sc_row;
    for (int g = tx; g < ng_row; g += 256) {
        float vf[16];
        (void)decode_g(g, vf);
        __align__(16) int8_t q8[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            q8[e] = int8_t(__float2int_rn(fminf(fmaxf(vf[e] * inv, -127.f), 127.f)));
        }
        *reinterpret_cast<uint4 *>(w8 + size_t(row) * size_t(k) + size_t(g) * 16u) =
            *reinterpret_cast<const uint4 *>(q8);
    }
}
// k5: per 32 weights 16 nibble bytes (k4 order) + the 32 high bits; one thread per 16-weight group
__global__ void k5_dequant_h_k(const uint8_t * w5, const uint8_t * kh, __half * out, int64_t ngroups, int k, bool tiled = false) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int64_t blk = g / 2;
    const int h = int(g % 2);
    const int64_t row = blk / (k / 32);
    const int sblk = int(blk % (k / 32));
    const int64_t at = u4h_block_off(int(row), sblk, k / 32, 20, false);
    const int64_t tb = (int64_t(row >> 4) * ((k / 32) >> 2) + (sblk >> 2)) * 1280;
    const int slot = ((int(row) & 15) << 2) | (sblk & 3);
    const uint8_t * b = (tiled ? w5 + tb + slot * 16 : w5 + at) + h * 8;
    const uint32_t hi = *reinterpret_cast<const uint32_t *>(tiled ? w5 + tb + 1024 + slot * 4 : w5 + at + 16) >> (16 * h);
    const __half2 s = k4_sm(kh + (row * (k / 256) + sblk / 8) * 16, sblk % 8);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = ((b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF) | int(((hi >> e) & 1) << 4);
        v[e] = __hfma(__int2half_rn(q), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void k5_dequant_h(const uint8_t * w5, const uint8_t * kh, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    k5_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w5, kh, out, ng, k);
}
__global__ void u5h_dequant_h_k(const uint8_t * w5, const uint2 * aux, __half * out, int64_t ngroups, int k, bool tiled = false) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int nh = k / 16, row = int(g / nh), gh = int(g % nh), sblk = gh >> 1, h = gh & 1;
    const uint8_t * b = w5 + u4h_block_off(row, sblk, k / 32, 16, tiled) + h * 8;
    const uint2 qa = aux[int64_t(row) * (k / 32) + sblk];
    const uint32_t hi = qa.x >> (16 * h);
    const __half2 s = *reinterpret_cast<const __half2 *>(&qa.y);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = ((b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF) | int(((hi >> e) & 1) << 4);
        v[e] = __hfma(__int2half_rn(q), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void u5h_dequant_h(const uint8_t * w5, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    u5h_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w5, static_cast<const uint2 *>(aux), out, ng, k, false);
}
__global__ void u5s_dequant_h_k(const uint8_t * w5, const uint8_t * aux, __half * out, int64_t ngroups, int k, bool tiled = false) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int nh = k / 16, nb = k / 32, row = int(g / nh), gh = int(g % nh), sblk = gh >> 1, h = gh & 1;
    const uint8_t * b = w5 + u4h_block_off(row, sblk, nb, 16, tiled) + h * 8;
    const uint8_t * r_aux = aux + int64_t(row) * nb * 6;
    const uint32_t hi = reinterpret_cast<const uint32_t *>(r_aux)[sblk] >> (16 * h);
    const float fd = __half2float(reinterpret_cast<const __half *>(r_aux + nb * 4)[sblk]);
    const __half2 s = __floats2half2_rn(fd, -16.f * fd);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int u = e / 4, j = e % 4;
        const int q = ((b[(u / 2) * 4 + j] >> ((u % 2) * 4)) & 0xF) | int(((hi >> e) & 1) << 4);
        v[e] = __hfma(__int2half_rn(q), __low2half(s), __high2half(s));
    }
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void u5s_dequant_h(const uint8_t * w5, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    u5s_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w5, static_cast<const uint8_t *>(aux), out, ng, k, false);
}

void k4_dequant_h(const uint8_t * w4, const uint8_t * kh, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    k4_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w4, kh, out, ng, k);
}

void u4h_dequant_h(const uint8_t * w4, const __half2 * sm, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    u4h_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w4, sm, out, ng);
}

void embed_multi_bf16(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += kEmbedGridY)  // grid y = token, at most 65,535 per launch
        embed_multi_bf16_k<<<dim3((k + 255) / 256, std::min(kEmbedGridY, n - t0)), 256, 0, s>>>(static_cast<const __nv_bfloat16 *>(w), dtok + t0, y + int64_t(t0) * k, k);
}
void embed_multi_q8_0(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += kEmbedGridY)  // grid y = token, at most 65,535 per launch
        embed_multi_q8_0_k<<<dim3((k + 255) / 256, std::min(kEmbedGridY, n - t0)), 256, 0, s>>>(static_cast<const uint8_t *>(w), dtok + t0, y + int64_t(t0) * k, k);
}

void embed_multi_iq3s(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    iq3s_row_k<<<dim3((k + 255) / 256, n), 256, 0, s>>>(static_cast<const uint8_t *>(w), 0, y, k, dtok);
}

static __global__ void bf16_matvec_cols_k(const __nv_bfloat16 * w, const __nv_bfloat16 * x, __nv_bfloat16 * y, int rows,
                                          int k, int ldy) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, n = blockIdx.y, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(r) * k);
    const uint4 * xr = reinterpret_cast<const uint4 *>(x + int64_t(n) * k);
    float acc = 0.f;
    for (int i = lane; i < k / 8; i += 32) {
        const uint4 a = __ldg(&wr[i]), b = __ldg(&xr[i]);
        const auto * ah = reinterpret_cast<const __nv_bfloat162 *>(&a);
        const auto * bh = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fa = __bfloat1622float2(ah[j]), fb = __bfloat1622float2(bh[j]);
            acc = fmaf(fa.x, fb.x, acc);
            acc = fmaf(fa.y, fb.y, acc);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) y[int64_t(n) * ldy + r] = __float2bfloat16_rn(acc);
}

void bf16_matvec_cols(const __nv_bfloat16 * w, const __nv_bfloat16 * x, __nv_bfloat16 * y, int rows, int k, int ncols,
                      cudaStream_t s, int ldy) {
    if (k % 256) throw std::invalid_argument("bf16_matvec_cols: k must be a multiple of 256");
    bf16_matvec_cols_k<<<dim3(unsigned((rows + 7) / 8), unsigned(ncols)), 256, 0, s>>>(w, x, y, rows, k, ldy ? ldy : rows);
}


void iq3x_matvec_bf16(const uint8_t * w3, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                      int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 5>(w3, reinterpret_cast<const __half2 *>(rec), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void iq3x_matvec(const uint8_t * w3, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                 cudaStream_t s) {
    u4h_launch<float, 5>(w3, reinterpret_cast<const __half2 *>(rec), xh, y, rows, k, ncols, s);
}

void iq3_matvec_bf16(const uint8_t * w3, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 4>(w3, reinterpret_cast<const __half2 *>(rec), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void iq3_matvec(const uint8_t * w3, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    u4h_launch<float, 4>(w3, reinterpret_cast<const __half2 *>(rec), xh, y, rows, k, ncols, s);
}


void k3_matvec_bf16(const uint8_t * w3, const uint8_t * kr, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 2>(w3, reinterpret_cast<const __half2 *>(kr), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void k3_matvec(const uint8_t * w3, const uint8_t * kr, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t s) {
    u4h_launch<float, 2>(w3, reinterpret_cast<const __half2 *>(kr), xh, y, rows, k, ncols, s);
}

void k4_matvec_bf16(const uint8_t * w4, const uint8_t * kh, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 1>(w4, reinterpret_cast<const __half2 *>(kh), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void k4_matvec(const uint8_t * w4, const uint8_t * kh, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t s) {
    u4h_launch<float, 1>(w4, reinterpret_cast<const __half2 *>(kh), xh, y, rows, k, ncols, s);
}

template <int FMT>
static void ud_dispatch_bf16(const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                             int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, FMT>(w, reinterpret_cast<const __half2 *>(rec), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void udq_matvec_bf16(int fmt, const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    switch (fmt) {
        case 8: ud_dispatch_bf16<8>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        case 9: ud_dispatch_bf16<9>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        case 10: ud_dispatch_bf16<10>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        case 11: ud_dispatch_bf16<11>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        case 12: ud_dispatch_bf16<12>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        case 17: ud_dispatch_bf16<17>(w, rec, xh, y, rows, k, ncols, s, ldy); break;
        default: throw std::invalid_argument("udq_matvec: unknown format");
    }
}
void udq_matvec(int fmt, const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    const auto * r = reinterpret_cast<const __half2 *>(rec);
    switch (fmt) {
        case 8: u4h_launch<float, 8>(w, r, xh, y, rows, k, ncols, s); break;
        case 9: u4h_launch<float, 9>(w, r, xh, y, rows, k, ncols, s); break;
        case 10: u4h_launch<float, 10>(w, r, xh, y, rows, k, ncols, s); break;
        case 11: u4h_launch<float, 11>(w, r, xh, y, rows, k, ncols, s); break;
        case 12: u4h_launch<float, 12>(w, r, xh, y, rows, k, ncols, s); break;
        case 17: u4h_launch<float, 17>(w, r, xh, y, rows, k, ncols, s); break;
        default: throw std::invalid_argument("udq_matvec: unknown format");
    }
}
void k6_matvec_bf16(const uint8_t * w6, const uint8_t * kr, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 7>(w6, reinterpret_cast<const __half2 *>(kr), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void k6_matvec(const uint8_t * w6, const uint8_t * kr, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t s) {
    u4h_launch<float, 7>(w6, reinterpret_cast<const __half2 *>(kr), xh, y, rows, k, ncols, s);
}
void k5_matvec_bf16(const uint8_t * w5, const uint8_t * kh, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t s, int ldy) {
    u4h_launch<__nv_bfloat16, 6>(w5, reinterpret_cast<const __half2 *>(kh), xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}
void k5_matvec(const uint8_t * w5, const uint8_t * kh, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t s) {
    u4h_launch<float, 6>(w5, reinterpret_cast<const __half2 *>(kh), xh, y, rows, k, ncols, s);
}

void u4h_matvec_bf16(const uint8_t * w4, const __half2 * sm, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    u4h_launch(w4, sm, xh, y, rows, k, ncols, s, -1, nullptr, ldy);
}

void u4h_matvec(const uint8_t * w4, const __half2 * sm, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    u4h_launch(w4, sm, xh, y, rows, k, ncols, s);
}
void u4h_matvec_ids(const uint8_t * w4, const __half2 * sm, const uint32_t * rid, const __half * xh, float * y, int rows,
                    int k, int ncols, cudaStream_t s) {
    u4h_launch(w4, sm, xh, y, rows, k, ncols, s, -1, rid);
}

void u4h_matvec_mt(const uint8_t * w4, const __half2 * sm, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                   int ncols, int mt, cudaStream_t s) {
    u4h_launch(w4, sm, xh, y, rows, k, ncols, s, mt);
}

template <int FMT, bool DT = false>
static void tune_impl(const uint8_t * w4, const __half2 * sm, int rows, int k, cudaStream_t s) {
    if (!tqllm::has_mma_m16n8()) return;  // times the MMA row tilings; the SIMT path has nothing to tune
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
    {
        std::lock_guard<std::mutex> lk(u4h_tuned_mutex());
        if (u4h_tuned<FMT + (DT ? 64 : 0)>().count({dev, rows, k * 2})) return;
    }
    if (!tune_pointer_ok(w4)) return;
    __half * x = nullptr;
    __nv_bfloat16 * y = nullptr;
    tune_scratch(&x, size_t(8) * k * 2, &y, size_t(8) * rows * 2, "u4h_tune");
    cudaMemsetAsync(x, 0, size_t(8) * k * 2, s);
    int best_cols[2] = {1, 1};
    float best_ms_cols[2] = {0.f, 0.f};
    for (int ci = 0; ci < 2; ++ci) {
        const int cols = ci == 0 ? 1 : 8;
        int best = 1;
        float best_ms = 1e30f;
        for (int mt : {1, 2, 4, 5, 11, 12}) {  // 5: MT 1 with prefetch; 11/12: NW=4 MT 1/2 (8-chain bit-identical)
            for (int i = 0; i < 3; ++i) u4h_launch<__nv_bfloat16, FMT, DT>(w4, sm, x, y, rows, k, cols, s, mt);
            const float ms = timed_cold([&] { u4h_launch<__nv_bfloat16, FMT, DT>(w4, sm, x, y, rows, k, cols, s, mt); }, 12, s);
            if (ms < best_ms * 0.98f) best_ms = ms, best = mt;
        }
        best_cols[ci] = best;
        best_ms_cols[ci] = best_ms;
    }
    tune_done(x, y, "u4h_tune");
    {
        std::lock_guard<std::mutex> lk(u4h_tuned_mutex());
        auto & tm = u4h_tuned<FMT + (DT ? 64 : 0)>();
        tm[{dev, rows, k * 2}] = best_cols[0];
        tm[{dev, rows, k * 2 + 1}] = best_cols[1];
        u4h_tuned_gen().fetch_add(1, std::memory_order_release);
    }
    if (tqllm::debug_on("tune")) {
        std::fprintf(stderr, "u4h_tune fmt %d%s %d x %d, 1 col -> MT %d (%.1f us)\n", FMT, DT ? " tiled" : "", rows, k, best_cols[0], best_ms_cols[0] * 1000.f);
        std::fprintf(stderr, "u4h_tune fmt %d%s %d x %d, 8 col -> MT %d (%.1f us)\n", FMT, DT ? " tiled" : "", rows, k, best_cols[1], best_ms_cols[1] * 1000.f);
    }
}

void u4h_tune(const uint8_t * w4, const __half2 * sm, int rows, int k, cudaStream_t s) { tune_impl<0>(w4, sm, rows, k, s); }
void iq3x_tune(const uint8_t * w3, const uint8_t * rec, int rows, int k, cudaStream_t s) {
    tune_impl<5>(w3, reinterpret_cast<const __half2 *>(rec), rows, k, s);
}
void iq3_tune(const uint8_t * w3, const uint8_t * rec, int rows, int k, cudaStream_t s) {
    tune_impl<4>(w3, reinterpret_cast<const __half2 *>(rec), rows, k, s);
}
void k4_tune(const uint8_t * w4, const uint8_t * kh, int rows, int k, cudaStream_t s) {
    tune_impl<1>(w4, reinterpret_cast<const __half2 *>(kh), rows, k, s);
}
// matvec through the u4h kernel for any u4h-family fmt (incl. 13 iq4n, 14 iq4l, 15 i8h); mt as u4h_launch (-1: tuned)
void u4h_family_matvec_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k,
                           int ncols, cudaStream_t s) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    switch (fmt) {
        case 13: u4h_launch<float, 13>(w, a, xh, y, rows, k, ncols, s); break;
        case 14: u4h_launch<float, 14>(w, a, xh, y, rows, k, ncols, s); break;
        case 15: u4h_launch<float, 15>(w, a, xh, y, rows, k, ncols, s); break;
        case 16: u4h_launch<float, 16>(w, a, xh, y, rows, k, ncols, s); break;
        case 18: u4h_launch<float, 18>(w, a, xh, y, rows, k, ncols, s); break;
        case 19: u4h_launch<float, 19>(w, a, xh, y, rows, k, ncols, s); break;
        case 20: u4h_launch<float, 20>(w, a, xh, y, rows, k, ncols, s); break;
        default: throw std::invalid_argument("u4h_family_matvec_f32: fmt not wired");
    }
}
void u4h_family_tune(int fmt, const uint8_t * w, const void * aux, int rows, int k, cudaStream_t s) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    switch (fmt) {
        case 13: tune_impl<13>(w, a, rows, k, s); break;
        case 14: tune_impl<14>(w, a, rows, k, s); break;
        case 15: tune_impl<15>(w, a, rows, k, s); break;
        case 16: tune_impl<16>(w, a, rows, k, s); break;
        case 18: tune_impl<18>(w, a, rows, k, s); break;
        case 19: tune_impl<19>(w, a, rows, k, s); break;
        case 20: tune_impl<20>(w, a, rows, k, s); break;
        default: throw std::invalid_argument("u4h_family_tune: fmt not wired");
    }
}
void u4h_family_matvec_bf16(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows,
                            int k, int ncols, cudaStream_t s, int ldy, int mt) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    switch (fmt) {
        case 13: u4h_launch<__nv_bfloat16, 13>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 14: u4h_launch<__nv_bfloat16, 14>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 15: u4h_launch<__nv_bfloat16, 15>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 16: u4h_launch<__nv_bfloat16, 16>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 18: u4h_launch<__nv_bfloat16, 18>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 19: u4h_launch<__nv_bfloat16, 19>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 20: u4h_launch<__nv_bfloat16, 20>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 6: u4h_launch<__nv_bfloat16, 6>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        default: throw std::invalid_argument("u4h_family_matvec: fmt not wired");
    }
}

// ---- dense matrices stored as 16-row x 4-block tiles (dense_tiled_bpb: K6, K5): same kernels and bits, tiled loads ----
int dense_tiled_block_bytes(int fmt) { return dense_tiled_bpb(fmt); }
void u4h_dense_tile(void * w, int fmt, int rows, int k, cudaStream_t s) {
    const int bpb = dense_tiled_bpb(fmt);
    if (!bpb || rows % 16 || (k / 32) % 4) throw std::invalid_argument("u4h_dense_tile: format or shape without tiles");
    if (fmt == 6) { k5_dense_tile_device(w, rows, k, s); return; }
    tile_expert_rows_device(static_cast<char *>(w), 1, rows, k, bpb, s);
}
void u4h_dense_tiled_matvec_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k, int ncols,
                                cudaStream_t s, int ldy) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    switch (fmt) {
        case 6: u4h_launch<float, 6, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 7: u4h_launch<float, 7, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 15: u4h_launch<float, 15, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 16: u4h_launch<float, 16, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 18: u4h_launch<float, 18, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 19: u4h_launch<float, 19, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        case 20: u4h_launch<float, 20, true>(w, a, xh, y, rows, k, ncols, s, -1, nullptr, ldy); break;
        default: throw std::invalid_argument("u4h_dense_tiled_matvec: format without tiles");
    }
}
void u4h_dense_tiled_matvec_bf16(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                                 int ncols, cudaStream_t s, int ldy, int mt) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    switch (fmt) {
        case 6: u4h_launch<__nv_bfloat16, 6, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 7: u4h_launch<__nv_bfloat16, 7, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 15: u4h_launch<__nv_bfloat16, 15, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 16: u4h_launch<__nv_bfloat16, 16, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 18: u4h_launch<__nv_bfloat16, 18, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 19: u4h_launch<__nv_bfloat16, 19, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        case 20: u4h_launch<__nv_bfloat16, 20, true>(w, a, xh, y, rows, k, ncols, s, mt, nullptr, ldy); break;
        default: throw std::invalid_argument("u4h_dense_tiled_matvec: format without tiles");
    }
}
void u4h_dense_tiled_tune(int fmt, const uint8_t * w, const void * aux, int rows, int k, cudaStream_t s) {
    const auto * a = reinterpret_cast<const __half2 *>(aux);
    if (fmt == 6) tune_impl<6, true>(w, a, rows, k, s);
    else if (fmt == 7) tune_impl<7, true>(w, a, rows, k, s);
    else if (fmt == 15) tune_impl<15, true>(w, a, rows, k, s);
    else if (fmt == 16) tune_impl<16, true>(w, a, rows, k, s);
    else if (fmt == 18) tune_impl<18, true>(w, a, rows, k, s);
    else if (fmt == 19) tune_impl<19, true>(w, a, rows, k, s);
    else if (fmt == 20) tune_impl<20, true>(w, a, rows, k, s);
}
bool u4h_dense_tiled_gemm_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k, int ncols,
                              cudaStream_t s, int ldy) {
    switch (fmt) {
        case 0: u4h_gemm_launch<0, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 6: u4h_gemm_launch<6, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 7: u4h_gemm_launch<7, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 15: u4h_gemm_launch<15, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 16: u4h_gemm_launch<16, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 18: u4h_gemm_launch<18, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 19: u4h_gemm_launch<19, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        case 20: u4h_gemm_launch<20, float, true>(w, aux, xh, y, rows, k, ncols, s, ldy); return true;
        default: return false;
    }
}
void u4h_dense_tiled_gemm(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                          cudaStream_t s, int ldy) {
    switch (fmt) {
        case 6: u4h_gemm_launch<6, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 7: u4h_gemm_launch<7, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 15: u4h_gemm_launch<15, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 16: u4h_gemm_launch<16, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 18: u4h_gemm_launch<18, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 19: u4h_gemm_launch<19, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        case 20: u4h_gemm_launch<20, __nv_bfloat16, true>(w, aux, xh, y, rows, k, ncols, s, ldy); break;
        default: throw std::invalid_argument("u4h_dense_tiled_gemm: format without tiles");
    }
}
void u4h_dense_tiled_dequant_h(int fmt, const uint8_t * w, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    const auto * r = static_cast<const uint8_t *>(aux);
    if (fmt == 6) k5_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, r, out, ng, k, true);
    else if (fmt == 7) k6_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, r, out, ng, k, true);
    else if (fmt == 15) i8h_tiled_dequant_h_k<false><<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, static_cast<const __half *>(aux), out, ng, k);
    else if (fmt == 16) nvf4_dequant_h(w, aux, out, 0, int(ng * 16 / k), k, s, true);
    else if (fmt == 18) i8h_tiled_dequant_h_k<true><<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, static_cast<const __half *>(aux), out, ng, k);
    else if (fmt == 19) u5h_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, static_cast<const uint2 *>(aux), out, ng, k, true);
    else if (fmt == 20) u5s_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w, r, out, ng, k, true);
    else throw std::invalid_argument("u4h_dense_tiled_dequant_h: format without tiles");
}
bool u4h_dense_tiled_dequant_i8(int fmt, const uint8_t * w, const void * aux, int8_t * w8, float * row_scale,
                                int rows, int k, cudaStream_t s) {
    if (fmt != 7 || rows <= 0 || k <= 0 || (rows & 15) != 0 || (k & 255) != 0 ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u) return false;
    if (k <= 4096) k6t_dequant_i8_k<<<rows, 256, 0, s>>>(w, static_cast<const uint8_t *>(aux), w8, row_scale, k);
    else k6t_dequant_i8_wide_k<<<rows, 256, 0, s>>>(w, static_cast<const uint8_t *>(aux), w8, row_scale, k);
    return true;
}

template <int FMT, bool DT>
static void u4h_pair_dispatch(const uint8_t * wa, const void * auxa, int rows_a, float * ya,
                              const uint8_t * wb, const void * auxb, int rows_b, float * yb,
                              const __half * xh, int k, int ncols, int mt, cudaStream_t s) {
    const auto * sa = reinterpret_cast<const __half2 *>(auxa);
    const auto * sb = reinterpret_cast<const __half2 *>(auxb);
    const int ta = (rows_a + 16 * mt - 1) / (16 * mt);
    const int tb = (rows_b + 16 * mt - 1) / (16 * mt);
    const int grid = ta + tb;
    if (ncols > 8) {
        if (mt >= 2) {
            u4h_matvec_k<16, float, 2, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
                wa, sa, xh, ya, rows_a, k, ncols, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
        } else {
            u4h_matvec_k<16, float, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
                wa, sa, xh, ya, rows_a, k, ncols, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
        }
        return;
    }
    if (mt == 4) {
        u4h_matvec_k<8, float, 4, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
            wa, sa, xh, ya, rows_a, k, ncols, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
    } else if (mt == 2) {
        u4h_matvec_k<8, float, 2, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
            wa, sa, xh, ya, rows_a, k, ncols, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
    } else if (ncols == 1) {
        u4h_matvec_k<1, float, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
            wa, sa, xh, ya, rows_a, k, 1, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
    } else {
        u4h_matvec_k<8, float, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(
            wa, sa, xh, ya, rows_a, k, ncols, nullptr, 0, nullptr, 1, false, wb, sb, yb, 0, rows_b, ta);
    }
}

bool u4h_pair_matvec_f32(int fmt, bool dt, const uint8_t * wa, const void * auxa, int rows_a, float * ya,
                         const uint8_t * wb, const void * auxb, int rows_b, float * yb,
                         const __half * xh, int k, int ncols, cudaStream_t s) {
    if (!tqllm::has_mma_m16n8() || ncols < 1 || k % 64) return false;
    if ((fmt == 6 || fmt == 7) && k % 256) return false;
    if (fmt != 6 && fmt != 7 && k % (fmt == 14 || fmt == 16 ? 128 : fmt == 15 || fmt == 18 || fmt == 0 ? 64 : 256)) return false;
    if (ncols > 16) {
        for (int c0 = 0; c0 < ncols; c0 += 16) {
            if (!u4h_pair_matvec_f32(fmt, dt, wa, auxa, rows_a, ya + int64_t(c0) * rows_a,
                                     wb, auxb, rows_b, yb + int64_t(c0) * rows_b,
                                     xh + int64_t(c0) * k, k, std::min(16, ncols - c0), s))
                return false;
        }
        return true;
    }
    const int mt = (rows_a + rows_b) >= 4096 ? 2 : 1;
    if (dt) {
        if (fmt == 6) { u4h_pair_dispatch<6, true>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true; }
        if (fmt == 7) { u4h_pair_dispatch<7, true>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true; }
        if (fmt == 15) { u4h_pair_dispatch<15, true>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true; }
        if (fmt == 16) { u4h_pair_dispatch<16, true>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true; }
        return false;
    }
    switch (fmt) {
        case 1: u4h_pair_dispatch<1, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 6: u4h_pair_dispatch<6, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 7: u4h_pair_dispatch<7, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 13: u4h_pair_dispatch<13, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 15: u4h_pair_dispatch<15, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 16: u4h_pair_dispatch<16, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        case 18: u4h_pair_dispatch<18, false>(wa, auxa, rows_a, ya, wb, auxb, rows_b, yb, xh, k, ncols, mt, s); return true;
        default: return false;
    }
}

namespace nvf4_grp4 {
struct Nvf4Group4Desc {
    const uint8_t * w[4];
    const __half2 * sm[4];
};
template <int NCOL, int NW = 4>
__global__ void __launch_bounds__(NW * 32) nvf4t_group4_k(Nvf4Group4Desc desc, int rows, int k, int nc,
                                                          const __half * xh, int ldx, int x_stride,
                                                          float * y, int ldy, int y_stride) {
#if !TQLLM_SM70_PATH
    constexpr int NT = (NCOL + 7) / 8;
    __shared__ float red[NW][32][4 * NT];
    const int gr = int(blockIdx.z);
    const uint8_t * w4 = desc.w[gr];
    const __half2 * sm = desc.sm[gr];
    const __half * xg = xh + int64_t(gr) * x_stride;
    float * yg = y + int64_t(gr) * y_stride;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16, nb = k / 32;
    const uint32_t NEG1024 = 0xE400E400u;
    float c[NT][4] = {};
    for (int s0 = warp * 4; s0 < nb; s0 += NW * 4) {
        const int s = s0 + t;
        const bool ok = s < nb;
        uint4 x[NT][4];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[tt][i] = make_uint4(0, 0, 0, 0);
        if (ok) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt)
                if (8 * tt + g < nc) {
                    const uint4 * xp = reinterpret_cast<const uint4 *>(xg + int64_t(8 * tt + g) * ldx + int64_t(s) * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[tt][i] = __ldg(&xp[i]);
                }
        }
        const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
        U4hTile<16, false, true> q;
        q.load(w4, sm, k, ra, rb, s, nb, ok);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t wa4[4], wb4[4];
            q.codes(h, s, ok, nullptr, wa4, wb4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t d0 = hfma2u(hadd2u(__byte_perm(wa4[u], 0x64646464u, 0x5140), NEG1024), q.sa[h], q.ma[h]);
                const uint32_t d1 = hfma2u(hadd2u(__byte_perm(wb4[u], 0x64646464u, 0x5140), NEG1024), q.sb[h], q.mb[h]);
                const uint32_t d2 = hfma2u(hadd2u(__byte_perm(wa4[u], 0x64646464u, 0x5342), NEG1024), q.sa[h], q.ma[h]);
                const uint32_t d3 = hfma2u(hadd2u(__byte_perm(wb4[u], 0x64646464u, 0x5342), NEG1024), q.sb[h], q.mb[h]);
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    const uint4 xa = x[tt][2 * h], xb = x[tt][2 * h + 1];
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    mma_f16(c[tt], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                }
            }
        }
    }
#pragma unroll
    for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][lane][4 * tt + i] = c[tt][i];
    __syncthreads();
    if (warp < NT) {
        const int tt = warp;
        float v[4] = {};
        for (int w2 = 0; w2 < NW; ++w2)
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += red[w2][lane][4 * tt + i];
        const int n0 = 8 * tt + 2 * t, n1 = n0 + 1, r = row0 + g;
        if (r < rows) {
            if (n0 < nc) yg[int64_t(n0) * ldy + r] = v[0];
            if (n1 < nc) yg[int64_t(n1) * ldy + r] = v[1];
        }
        if (r + 8 < rows) {
            if (n0 < nc) yg[int64_t(n0) * ldy + r + 8] = v[2];
            if (n1 < nc) yg[int64_t(n1) * ldy + r + 8] = v[3];
        }
    }
#endif
}
}  // namespace nvf4_grp4

bool u4h_group4_nvf4t_f32(const uint8_t * const * w, const void * const * aux, int rows, int k, int ncols,
                          const __half * xh, int ldx, int x_stride, float * y, int ldy, int y_stride, cudaStream_t s) {
    if (!tqllm::has_mma_m16n8() || ncols < 1 || ncols > 32 || (k % 128) || (rows % 16)) return false;
    nvf4_grp4::Nvf4Group4Desc desc;
    for (int g = 0; g < 4; ++g) {
        desc.w[g] = w[g];
        desc.sm[g] = reinterpret_cast<const __half2 *>(aux[g]);
    }
    const dim3 grid((rows + 15) / 16, 1, 4);
    if (ncols == 1) nvf4_grp4::nvf4t_group4_k<1><<<grid, 128, 0, s>>>(desc, rows, k, ncols, xh, ldx, x_stride, y, ldy, y_stride);
    else if (ncols <= 8) nvf4_grp4::nvf4t_group4_k<8><<<grid, 128, 0, s>>>(desc, rows, k, ncols, xh, ldx, x_stride, y, ldy, y_stride);
    else if (ncols <= 16) nvf4_grp4::nvf4t_group4_k<16><<<grid, 128, 0, s>>>(desc, rows, k, ncols, xh, ldx, x_stride, y, ldy, y_stride);
    else if (ncols <= 24) nvf4_grp4::nvf4t_group4_k<24><<<grid, 128, 0, s>>>(desc, rows, k, ncols, xh, ldx, x_stride, y, ldy, y_stride);
    else nvf4_grp4::nvf4t_group4_k<32><<<grid, 128, 0, s>>>(desc, rows, k, ncols, xh, ldx, x_stride, y, ldy, y_stride);
    return true;
}

void udq_tune(int fmt, const uint8_t * w, const uint8_t * rec, int rows, int k, cudaStream_t s) {
    const auto * r = reinterpret_cast<const __half2 *>(rec);
    switch (fmt) {
        case 8: tune_impl<8>(w, r, rows, k, s); break;
        case 9: tune_impl<9>(w, r, rows, k, s); break;
        case 10: tune_impl<10>(w, r, rows, k, s); break;
        case 11: tune_impl<11>(w, r, rows, k, s); break;
        case 12: tune_impl<12>(w, r, rows, k, s); break;
        case 17: tune_impl<17>(w, r, rows, k, s); break;
        default: throw std::invalid_argument("udq_tune: unknown format");
    }
}
void k6_tune(const uint8_t * w6, const uint8_t * kr, int rows, int k, cudaStream_t s) {
    tune_impl<7>(w6, reinterpret_cast<const __half2 *>(kr), rows, k, s);
}
void k5_tune(const uint8_t * w5, const uint8_t * kh, int rows, int k, cudaStream_t s) {
    tune_impl<6>(w5, reinterpret_cast<const __half2 *>(kh), rows, k, s);
}
void k3_tune(const uint8_t * w3, const uint8_t * kr, int rows, int k, cudaStream_t s) {
    tune_impl<2>(w3, reinterpret_cast<const __half2 *>(kr), rows, k, s);
}

void k3_matvec_ids(const uint8_t * w3, const uint8_t * kr, const uint32_t * rid, const __half * xh, float * y, int rows, int k,
                   int ncols, cudaStream_t s) {
    u4h_launch<float, 2>(w3, reinterpret_cast<const __half2 *>(kr), xh, y, rows, k, ncols, s, -1, rid);
}

__global__ void h_to_bf16_k(const __half * x, __nv_bfloat16 * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(__half2float(x[i]));
}

void h_to_bf16(const __half * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    h_to_bf16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    f32_to_bf16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
    constexpr int NCH = 64;
    const int chunk = (len + NCH - 1) / NCH;
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(rows) * NCH * 16);
    if (chunk <= 256 * 16) topk16_chunk_k<true><<<dim3(NCH, rows), 256, 0, s>>>(x, len, chunk, cv, ci);
    else topk16_chunk_k<false><<<dim3(NCH, rows), 256, 0, s>>>(x, len, chunk, cv, ci);
    topk16_merge_k<<<rows, 256, 0, s>>>(cv, ci, NCH * 16, vals, idx);
}

void bf16_to_h(const __nv_bfloat16 * x, __half * y, int n, cudaStream_t s) {
    bf16_to_h_k<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
}

void bf16_to_f32(const __nv_bfloat16 * x, float * y, int n, cudaStream_t s) {
    bf16_to_f32_k<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
}

} // namespace tqllm_cuda
