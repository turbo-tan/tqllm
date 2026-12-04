#pragma once
// A device matrix of a loaded model that another component reads in place instead of loading its own copy (the tqSense
// embedding mode reads the chat engine's base matrices): GGUF Q8_0 blocks as stored, or the engine's I8H layout (int8
// [rows][cols] and one FP16 scale per 16 values, [rows][cols / 16]; Q8_0's per-32 scale repeated).
namespace tqllm {

struct WeightView {
    enum Kind { None, Q8_0, I8H } kind = None;
    const void * data = nullptr;    // Q8_0 blocks, or I8H int8 values
    const void * scales = nullptr;  // I8H: the FP16 scales
    int rows = 0, cols = 0;
};

}  // namespace tqllm
