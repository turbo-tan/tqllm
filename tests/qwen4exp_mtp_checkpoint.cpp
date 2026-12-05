#include "fn_checkpoint.hpp"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
template<class T>
void put(std::vector<char> & bytes, T value) {
    const auto * p = reinterpret_cast<const char *>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(value));
}

void text(std::vector<char> & bytes, const std::string & value) {
    put<uint64_t>(bytes, value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

void write_fixture(const std::string & path, bool sidecar) {
    const std::pair<const char *, uint32_t> metadata[] = {
        {"block_count", 1}, {"embedding_length", 64}, {"expert_count", 2}, {"expert_used_count", 1},
        {"expert_feed_forward_length", 32}, {"expert_shared_feed_forward_length", 32},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", 1}, {"ssm.time_step_rank", 1},
        {"ssm.state_size", 32}, {"ssm.conv_kernel", 4}, {"attention.head_count", 2},
        {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32},
        {"rope.freq_base", 10000},
    };
    std::vector<char> header = {'G', 'G', 'U', 'F'};
    put<uint32_t>(header, 3);
    put<uint64_t>(header, sidecar ? 3 : 0);
    put<uint64_t>(header, sidecar ? 0 : std::size(metadata) + 1);
    uint64_t payload_bytes = 0;
    if (sidecar) {
        for (const std::string projection : {"gate", "up", "down"}) {
            const bool down = projection == "down";
            text(header, "blk.1.ffn_" + projection + "_exps.weight");
            put<uint32_t>(header, 3);
            put<uint64_t>(header, down ? 32 : 64);
            put<uint64_t>(header, down ? 64 : 32);
            put<uint64_t>(header, down ? 3 : 2);
            put<uint32_t>(header, GGML_BF16);
            put<uint64_t>(header, payload_bytes);
            payload_bytes += 32 * 64 * (down ? 3 : 2) * sizeof(uint16_t);
        }
    } else {
        text(header, "general.architecture");
        put<uint32_t>(header, 8);
        text(header, "qwen4exp");
        for (const auto & [key, value] : metadata) {
            text(header, std::string("qwen4exp.") + key);
            put<uint32_t>(header, 4);
            put<uint32_t>(header, value);
        }
    }
    header.resize((header.size() + 31) / 32 * 32 + payload_bytes);
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(header.data(), header.size())), "could not write GGUF fixture");
}

// A wrong expert count in MTP down must be reported before the valid gate or up weights are replaced.
void rejects_incompatible_mtp_before_conversion() {
    const auto prefix = std::filesystem::temp_directory_path() / ("tqllm-mtp-" + std::to_string(getpid()));
    std::string trunk = prefix.string() + "-trunk.gguf", draft = prefix.string() + "-draft.gguf";
    struct Cleanup {
        const std::string & trunk, & draft;
        ~Cleanup() { std::filesystem::remove(trunk); std::filesystem::remove(draft); }
    } cleanup{trunk, draft};
    write_fixture(trunk, false);
    write_fixture(draft, true);
    char program[] = "test-qwen4exp-mtp-checkpoint", unused[] = "-", mtp[] = "--mtp";
    char * args[] = {program, unused, trunk.data(), mtp, draft.data()};
    Checkpoint checkpoint(std::size(args), args);

    std::string error;
    try { checkpoint.requant_mtp_experts_q8(); } catch (const std::runtime_error & e) { error = e.what(); }
    for (const std::string name : {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight"}) {
        require(checkpoint.file(name).file().tensors.at(name).type == GGML_BF16,
                "converted " + name + " before validating the MTP down shape");
    }
    require(error.find("expert shape differs for blk.1.ffn_down_exps.weight") != std::string::npos,
            "expected a named error for the MTP down shape");
}
}

int main() try {
    rejects_incompatible_mtp_before_conversion();
    std::puts("PASS rejects_incompatible_mtp_before_conversion");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL rejects_incompatible_mtp_before_conversion: %s\n", e.what());
    return 1;
}
