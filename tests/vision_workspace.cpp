#include "vision.hpp"
#include "vision_plan.hpp"
#include "platform/os_file.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
constexpr size_t expected_output = 16 * 16 * 4;
constexpr size_t expected_workspace = 64 * (48 + 8 + 6 * 128 + 256 + 256 + 4096) + expected_output;
// vision_plan.hpp: the buffers, the previous output and the server's embedding copy, the margin
constexpr size_t expected_need = expected_workspace + 2 * expected_output + tqllm::kVisionMarginBytes;
std::unordered_set<void *> live_allocations;
bool inject_failure = false, injected = false;
size_t allocated_bytes = 0;

template<class T>
void put(std::string & out, T value) {
    out.append(reinterpret_cast<const char *>(&value), sizeof(value));
}

void text(std::string & out, const std::string & value) {
    put<uint64_t>(out, value.size());
    out += value;
}

void write_projector(const std::filesystem::path & path, uint32_t heads = 1, uint64_t positions = 64, uint64_t width = 32) {
    std::string metadata, tensors, data;
    text(metadata, "clip.projector_type");
    put<uint32_t>(metadata, 8);
    text(metadata, "qwen3vl_merger");
    const std::pair<const char *, uint32_t> fields[] = {
        {"embedding_length", 32}, {"feed_forward_length", 64}, {"block_count", 1},
        {"attention.head_count", heads}, {"patch_size", 2}, {"projection_dim", 16},
    };
    for (const auto & [key, value] : fields) {
        text(metadata, std::string("clip.vision.") + key);
        put<uint32_t>(metadata, 4);
        put(metadata, value);
    }

    uint64_t count = 0;
    auto tensor = [&](const std::string & name, uint64_t width, uint64_t height = 0, float value = 0.f) {
        text(tensors, name);
        put<uint32_t>(tensors, height ? 2 : 1);
        put(tensors, width);
        if (height) put(tensors, height);
        put<uint32_t>(tensors, 0);  // GGML_F32
        data.resize((data.size() + 31) / 32 * 32);
        put<uint64_t>(tensors, data.size());
        for (size_t i = 0; i < width * std::max<uint64_t>(height, 1); ++i) put(data, value);
        ++count;
    };
    auto linear = [&](const std::string & name, uint64_t in, uint64_t out, float bias = 0.f) {
        tensor(name + ".weight", in, out);
        tensor(name + ".bias", out, 0, bias);
    };
    linear("v.patch_embd", 12, 32);
    tensor("v.patch_embd.weight.1", 12, 32);
    if (positions) tensor("v.position_embd.weight", width, positions);
    for (const char * name : {"v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln"}) {
        tensor(std::string(name) + ".weight", 32);
        tensor(std::string(name) + ".bias", 32);
    }
    linear("v.blk.0.attn_qkv", 32, 96);
    linear("v.blk.0.attn_out", 32, 32);
    linear("v.blk.0.ffn_up", 32, 64);
    linear("v.blk.0.ffn_down", 64, 32);
    linear("mm.0", 128, 128);
    linear("mm.2", 128, 16, 2.f);

    std::string header = "GGUF";
    put<uint32_t>(header, 3);
    put(header, count);
    put<uint64_t>(header, 1 + std::size(fields));
    header += metadata + tensors;
    header.resize((header.size() + 31) / 32 * 32);
    if (!(std::ofstream(path, std::ios::binary) << header << data))
        throw std::runtime_error("could not write the vision fixture");
}

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}

#ifdef TQLLM_WRAP_VISION_ALLOCATIONS
extern "C" cudaError_t __real_cudaMalloc(void **, size_t);
extern "C" cudaError_t __real_cudaFree(void *);

extern "C" cudaError_t __wrap_cudaMalloc(void ** p, size_t bytes) {
    constexpr size_t score_bytes = 64 * 1024 * sizeof(float);
    if (inject_failure && !injected && bytes == score_bytes) {
        injected = true;
        return cudaErrorMemoryAllocation;
    }
    const auto status = __real_cudaMalloc(p, bytes);
    if (inject_failure && status == cudaSuccess) {
        live_allocations.insert(*p);
        allocated_bytes += bytes;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaFree(void * p) {
    live_allocations.erase(p);
    return __real_cudaFree(p);
}
#endif

int main(int argc, char ** argv) try {
    const bool retry = argc == 2 && std::string(argv[1]) == "retry";
    if (!retry && argc != 1) throw std::runtime_error("expected no arguments or retry");
    const auto path = std::filesystem::temp_directory_path() / ("tqllm-vision-" + std::to_string(tqllm::os::process_id()) + ".gguf");
    struct RemoveFixture {
        const std::filesystem::path & path;
        ~RemoveFixture() { std::error_code error; std::filesystem::remove(path, error); }
    } cleanup{path};
    for (const uint32_t heads : {0u, 64u, 0xffffffffu}) {  // refused with an error, not a stopped process
        write_projector(path, heads);
        bool refused = false;
        try { tqllm::VisionEncoder::load(path.string(), nullptr); } catch (const std::runtime_error &) { refused = true; }
        if (!refused) throw std::runtime_error("a projector with " + std::to_string(heads) + " attention heads was loaded");
    }
    for (const auto & [positions, width] : {std::pair<uint64_t, uint64_t>{63, 32}, {3, 32}, {0, 32}, {64, 48}, {64, 16}}) {  // not a square grid as wide as the model
        write_projector(path, 1, positions, width);
        bool refused = false;
        try { tqllm::VisionEncoder::load(path.string(), nullptr); } catch (const std::runtime_error &) { refused = true; }
        if (!refused) throw std::runtime_error("a position table of " + std::to_string(positions) + " x " + std::to_string(width) + " was loaded");
    }
    write_projector(path);
    const auto encoder = tqllm::VisionEncoder::load(path.string(), nullptr);
    tqllm::VisionImage image{16, 16, std::vector<float>(3 * 16 * 16, 1.f)};
    int nx = 0, ny = 0;
    int requests = 0;
    const auto * output = encoder->encode(image, nx, ny, [&](size_t bytes, size_t extra_headroom) {
        if (bytes != expected_need) throw std::runtime_error("incorrect required workspace budget");
        if (++requests == 1) {
            if (extra_headroom != 0) throw std::runtime_error("unexpected headroom on the first attempt");
            inject_failure = retry;
        } else {
            if (requests != 2 || !injected || !live_allocations.empty() || extra_headroom == 0)
                throw std::runtime_error("retry did not release its partial allocations and request extra headroom");
            allocated_bytes = 0;
        }
    });
    if (requests != (retry ? 2 : 1) || injected != retry || nx != 4 || ny != 4)
        throw std::runtime_error("incorrect retry count or image dimensions");
    if (retry && (allocated_bytes != expected_workspace || live_allocations.size() != 1))
        throw std::runtime_error("workspace budget did not match the allocations or scratch survived");
    std::vector<float> rows(size_t(nx) * ny * encoder->embd());
    check(cudaMemcpy(rows.data(), output, rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::all_of(rows.begin(), rows.end(), [](float v) { return v == 2.f; }))
        throw std::runtime_error("vision embeddings differ from the expected output");
    std::puts("vision-workspace: ok");
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "vision-workspace: %s\n", error.what());
    return 1;
}
