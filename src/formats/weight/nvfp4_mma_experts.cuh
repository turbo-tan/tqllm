#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm_cuda {

bool nvfp4_mma_available();

void nvfp4_quantize_act_h(const __half * x, int rows, int cols, uint8_t * codes, uint8_t * scales,
                          float * row_scale, cudaStream_t s);

void nvfp4_build_slot_tiles(const int * counts, int W, int bn, int * tile_slot, int * tile_j0,
                            int * tile_total, cudaStream_t s);

void nvfp4_grouped_gateup_q(const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu,
                            int rows, int cols, bool tiled, const uint8_t * xcodes, const uint8_t * xscales,
                            const float * xrow, int topk, const int * counts, const int * groups, int cap, int W,
                            const int * tile_slot, const int * tile_j0, int max_tiles, const int * tile_total,
                            uint8_t * acodes, uint8_t * ascales, cudaStream_t s, int bn = 128);

void nvfp4_grouped_down(const uint8_t * wd, const void * auxd, int rows, int cols, bool tiled,
                        const uint8_t * xcodes, const uint8_t * xscales, const float * xrow,
                        const int * counts, const int * groups, int cap, int W,
                        const int * tile_slot, const int * tile_j0, int max_tiles, const int * tile_total,
                        __nv_bfloat16 * y, cudaStream_t s, int bn = 128);

void nvfp4_fp16_grouped(const uint8_t * w, const void * aux, int rows, int cols, bool tiled,
                        const __half * x, __nv_bfloat16 * y,
                        const int * counts, const int * groups, int cap, int experts,
                        int topk, bool per_expert_input, cudaStream_t s,
                        int * tile_slot = nullptr, int * tile_j0 = nullptr, int * tile_total = nullptr);

void nvfp4_dense_mma_f32(const uint8_t * w, const void * aux, int rows, int cols, bool tiled,
                         const uint8_t * xcodes, const uint8_t * xscales, const float * xrow,
                         int n, float * y, cudaStream_t s);

}  // namespace tqllm_cuda
