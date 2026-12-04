// tqSense GGUF reader (tqsense.hpp).
#include "tqsense.hpp"

#include "dequant.hpp"

#include <stdexcept>

namespace tqllm {

namespace {
const std::string kPrefix = "tqsense.";

std::vector<float> to_f32(const GgufFile & f, const std::string & name) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end()) throw std::runtime_error("tqSense " + f.path + ": no tensor " + name);
    const GgufTensor & t = it->second;
    if (t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_BF16)
        throw std::runtime_error("tqSense " + f.path + ": " + name + " must be F32, F16 or BF16");
    uint64_t n = 1;
    for (uint64_t d : t.ne) n *= d;
    const auto raw = f.read(t);
    std::vector<float> out(n);
    dequantize_host(t.type, raw.data(), out.data(), int64_t(n));
    return out;
}
bool ends_with(const std::string & s, const std::string & x) {
    return s.size() > x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
}
}  // namespace

std::vector<TqSenseMode> tqsense_modes(const GgufFile & f) {
    std::vector<TqSenseMode> out;
    if (!is_tqsense(f)) return out;
    const std::string where = "tqSense " + f.path + ": ";
    if (f.num("tqsense.version") != 1) throw std::runtime_error(where + "tqsense.version " + std::to_string(f.num("tqsense.version")) + " (this build reads 1)");
    const auto it = f.kv.find("tqsense.modes");
    if (it == f.kv.end() || it->second.strs.empty()) throw std::runtime_error(where + "no tqsense.modes");
    std::map<std::string, size_t> at;
    for (const auto & name : it->second.strs) {
        if (name.empty() || name == "base" || at.count(name)) throw std::runtime_error(where + "bad or repeated mode name '" + name + "'");
        TqSenseMode m;
        m.name = name;
        m.kind = f.has(m.key("kind")) ? f.str(m.key("kind")) : "";
        if (m.kind != "causal" && m.kind != "embedding") throw std::runtime_error(where + "mode " + name + ": kind '" + m.kind + "'");
        m.rank = int(f.num(m.key("rank"), 0));
        m.scale = float(f.num(m.key("scale"), 1.0));
        if (f.has(m.key("source"))) m.source = f.str(m.key("source"));
        if (f.has(m.key("sha256"))) m.sha256 = f.str(m.key("sha256"));
        at[name] = out.size();
        out.push_back(std::move(m));
    }
    static const std::string sa = ".lora_a", sb = ".lora_b";
    std::map<std::pair<size_t, std::string>, int> halves;  // bit 1: lora_a, bit 2: lora_b
    for (const auto & [tname, t] : f.tensors) {
        if (tname.compare(0, kPrefix.size(), kPrefix) != 0) continue;
        const size_t dot = tname.find('.', kPrefix.size());
        const std::string mode = dot == std::string::npos ? "" : tname.substr(kPrefix.size(), dot - kPrefix.size());
        if (!at.count(mode) || dot + 1 >= tname.size()) throw std::runtime_error(where + tname + " is not a tensor of a listed mode");
        TqSenseMode & m = out[at[mode]];
        const std::string rest = tname.substr(dot + 1);
        if (ends_with(rest, sa) || ends_with(rest, sb)) {
            const bool a = ends_with(rest, sa);
            const std::string base = rest.substr(0, rest.size() - sa.size());
            auto & p = m.lora[base];
            (a ? p.first : p.second) = tname;
            halves[{at[mode], base}] |= a ? 1 : 2;
        } else {
            m.values[rest] = tname;
        }
    }
    for (const auto & [k, bits] : halves) {
        TqSenseMode & m = out[k.first];
        const std::string & base = k.second;
        if (bits != 3) throw std::runtime_error(where + "mode " + m.name + ": " + base + " has only one of lora_a / lora_b");
        const GgufTensor & ta = f.tensors.at(m.lora[base].first), & tb = f.tensors.at(m.lora[base].second);
        // ggml order: lora_a ne = {cols, rank}, lora_b ne = {rank, rows}
        if (ta.ne.size() != 2 || tb.ne.size() != 2 || ta.ne[1] != tb.ne[0] || ta.ne[1] == 0)
            throw std::runtime_error(where + "mode " + m.name + ": " + base + " factors " + gguf_shape_string(ta) + " / " +
                                     gguf_shape_string(tb) + " disagree on the rank");
        const auto ib = f.tensors.find(base);
        if (ib == f.tensors.end()) throw std::runtime_error(where + "mode " + m.name + ": " + base + " is not a tensor of the base");
        if (ib->second.ne.size() != 2 || ib->second.ne[0] != ta.ne[0] || ib->second.ne[1] != tb.ne[1])
            throw std::runtime_error(where + "mode " + m.name + ": " + base + " is " + gguf_shape_string(ib->second) + ", its add-on " +
                                     std::to_string(tb.ne[1]) + " x " + std::to_string(ta.ne[0]));
    }
    return out;
}

LoraTensor tqsense_lora(const GgufFile & f, const TqSenseMode & m, const std::string & base) {
    const auto it = m.lora.find(base);
    if (it == m.lora.end()) throw std::runtime_error("tqSense mode " + m.name + ": no add-on of " + base);
    const GgufTensor & ta = f.tensors.at(it->second.first), & tb = f.tensors.at(it->second.second);
    LoraTensor t;
    t.cols = int(ta.ne[0]);
    t.rank = int(ta.ne[1]);
    t.rows = int(tb.ne[1]);
    t.a = to_f32(f, it->second.first);
    t.b = to_f32(f, it->second.second);
    return t;
}

std::vector<float> tqsense_value(const GgufFile & f, const TqSenseMode & m, const std::string & name) {
    const auto it = m.values.find(name);
    if (it == m.values.end()) throw std::runtime_error("tqSense mode " + m.name + ": no value of " + name);
    return to_f32(f, it->second);
}

}  // namespace tqllm
