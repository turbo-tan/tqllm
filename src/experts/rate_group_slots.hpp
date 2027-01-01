#pragma once
// Rate groups (docs/reference/formats.md) for an engine whose expert reader takes padded slots (GgufTensor::slot_bytes): the up
// and the down stack of a layer become stacks of FNT slots, each with its own map. Host-only, no CUDA.
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

// Stack `t` of file `path` as slots of its widest rate. `bytes` stays what the stack's own record stores: the other groups
// keep their records in the file's table.
inline GgufTensor rate_groups_as_slots(const GgufTensor & t, const std::string & name, const std::string & path) {
    struct Expert { uint64_t offset; size_t bytes; uint32_t type; };
    struct Stack { std::shared_ptr<os::ReadFile> file; std::vector<Expert> experts; int rows, cols; size_t slot; };
    const uint64_t n = gguf_expert_count(t);
    const uint32_t widest = t.rate_groups ? t.rate_groups->parts.front().type : t.type, bank = fnt_slots_type(widest);
    const auto bad = [&](const std::string & why) -> void { throw std::runtime_error("rate groups of " + name + ": " + why); };
    if (!n || t.built()) bad("not a stored expert stack");
    if (!bank || t.ne[0] % uint64_t(gguf_fnt_group(widest))) bad("no slots for GGUF type " + std::to_string(widest) + " with this expert shape");
    auto st = std::make_shared<Stack>();
    const std::string file = t.file.empty() ? path : t.file;
    st->file = std::make_shared<os::ReadFile>(file);
    if (!st->file->ok()) bad("cannot open " + file);
    st->file->advise_random();
    st->rows = int(t.ne[1]);
    st->cols = int(t.ne[0]);
    st->slot = fnt_slot_bytes(st->rows, st->cols, gguf_fnt_kb(widest), gguf_fnt_group(widest));
    auto rates = std::make_shared<std::vector<uint8_t>>();
    auto order = std::make_shared<std::vector<uint64_t>>();
    for (uint64_t e = 0; e < n; ++e) {
        const GgufTensor s = gguf_expert_slice(t, e, name);
        if (fnt_slots_type(s.type) != bank) bad("expert " + std::to_string(e) + " has another group size than the widest rate");
        st->experts.push_back({s.offset, size_t(s.bytes), s.type});
        rates->push_back(uint8_t(gguf_fnt_kb(s.type)));
        order->push_back(s.offset);
    }
    GgufTensor out;
    out.type = bank;
    out.ne = t.ne;
    out.offset = t.offset;
    out.bytes = t.bytes;
    out.file = file;
    out.slot_bytes = st->slot;
    out.slice_layouts = std::move(rates);
    out.slice_disk_order = std::move(order);
    out.read_slice_body = [st, name](uint64_t e, char * dst, size_t bytes, bool drop_pages) {
        if (e >= st->experts.size() || !dst || bytes != st->slot) throw std::invalid_argument(name + ": not an expert slot of this stack");
        const Expert & x = st->experts[size_t(e)];
        thread_local std::vector<char> raw;
        if (raw.size() < x.bytes) raw.resize(x.bytes);
        const int64_t got = drop_pages ? st->file->read_direct_at(raw.data(), x.bytes, x.offset) : st->file->read_at(raw.data(), x.bytes, x.offset);
        if (got < 0 || size_t(got) != x.bytes) throw std::runtime_error(name + ": short read of expert " + std::to_string(e));
        fnt_slot_write(raw.data(), x.bytes, x.type, st->rows, st->cols, dst, bytes);
    };
    out.make_slice = [read = out.read_slice_body, slot = st->slot](uint64_t e) {
        std::vector<char> b(slot);
        read(e, b.data(), b.size(), false);
        return b;
    };
    return out;
}

// Every layer of `g` in which up or down has rate groups. The other stack of the layer becomes slots too, of its one rate:
// slots of the experts' own size need both.
inline void rate_groups_as_slots(GgufFile & g) {
    const std::string suffix = "ffn_up_exps.weight";
    for (auto & [name, up] : g.tensors) {
        if (name.size() < suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix)) continue;
        const std::string down_name = name.substr(0, name.size() - suffix.size()) + "ffn_down_exps.weight";
        const auto down = g.tensors.find(down_name);
        if (down == g.tensors.end() || (!up.rate_groups && !down->second.rate_groups)) continue;
        up = rate_groups_as_slots(up, name, g.path);
        down->second = rate_groups_as_slots(down->second, down_name, g.path);
    }
}

}  // namespace tqllm
