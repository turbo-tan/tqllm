#pragma once
// tqSense GGUF (tools/convert/tqsense/tqsense_format.py): a qwen35 base plus named modes a request selects. A mode holds
// low-rank add-ons of base matrices ("tqsense.<mode>.<base>.lora_a" [rank][cols], ".lora_b" [rows][rank]: W + B A, the
// scale folded into B) and its own values of small tensors ("tqsense.<mode>.<name>"). A causal mode runs in the chat
// engine as a runtime LoRA adapter (lora.hpp); an embedding mode carries a contextual pooling head (pplx.* metadata under
// "tqsense.<mode>.") for /v1/embeddings.
#include "gguf.hpp"
#include "lora.hpp"

#include <map>
#include <string>
#include <vector>

namespace tqllm {

struct TqSenseMode {
    std::string name, kind, source, sha256;  // kind: "causal" or "embedding"
    int rank = 0;
    float scale = 1.f;  // the scale a request in this mode runs the add-on at
    std::map<std::string, std::pair<std::string, std::string>> lora;  // base tensor -> (its lora_a, lora_b tensor names)
    std::map<std::string, std::string> values;                         // value name -> tensor name
    std::string key(const std::string & k) const { return "tqsense." + name + "." + k; }  // metadata key of this mode
};

// The modes of a tqSense GGUF in file order; empty for any other file. Throws on a malformed file (an unknown kind, a
// tensor of an unlisted mode, half a lora pair, factors whose ranks disagree or whose shapes do not match the base).
std::vector<TqSenseMode> tqsense_modes(const GgufFile & f);
inline bool is_tqsense(const GgufFile & f) { return f.has("tqsense.version"); }

// One add-on as a LoRA tensor (factor 1: the mode's scale is already in B)
LoraTensor tqsense_lora(const GgufFile & f, const TqSenseMode & m, const std::string & base);
// A mode's value of a small tensor as F32 (F32, F16 or BF16 in the file)
std::vector<float> tqsense_value(const GgufFile & f, const TqSenseMode & m, const std::string & name);

}  // namespace tqllm
