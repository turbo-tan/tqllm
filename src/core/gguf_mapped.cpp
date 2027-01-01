#include "gguf_mapped.hpp"
#include "dequant_host.hpp"
#include "hf_folder.hpp"
#include "fitq_file.hpp"
#include <map>
#include <set>
#include <mutex>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#include "platform/os_file.hpp"

namespace tqllm {
struct MappedGguf::Mapping {
    os::MappedFile file;
    std::mutex advice_mutex;
    std::set<size_t> random_tables;
    const char * data;
    size_t size;
    const std::string & path;
    explicit Mapping(const std::string & p) : file(p), data(file.data()), size(file.size()), path(file.path()) {}
};
// A Hugging Face folder (src/core/hf): tensors stored as is are views of their shard; tensors built on read (MLX
// 4-bit -> Q4_1, BF16 dequants) are built once and kept; routed experts are built per expert and owned by the caller;
// the per-layer token embedding is gathered by row from the shards.
struct MappedGguf::Folder {
    std::mutex lock;
    std::map<std::string, std::unique_ptr<Mapping>> shards;
    std::map<std::string, std::vector<char>> built;
    const Mapping & shard(const std::string & f) {
        std::lock_guard<std::mutex> hold(lock);
        auto & m = shards[f]; if (!m) m = std::make_unique<Mapping>(f);
        return *m;
    }
    GgufBytes bytes(const std::string & name, const GgufTensor & t, const GgufFile & file) {
        if (t.built()) {
            if (name.empty()) throw std::runtime_error("hf: a tensor built on read has no stored range");
            std::lock_guard<std::mutex> hold(lock);
            auto it = built.find(name);
            if (it == built.end()) it = built.emplace(name, file.read(t)).first;
            return {it->second.data(), it->second.size()};
        }
        const Mapping & m = shard(t.file);
        if (t.offset > m.size || t.bytes > m.size - t.offset) throw std::runtime_error("hf: tensor " + name + " exceeds its shard");
        return {m.data + t.offset, size_t(t.bytes)};
    }
};

MappedGguf::MappedGguf(const std::string & path, GgufDialect dialect) {
    if (fitq::is_fitq_source(path) || hf_folder(path)) { folder_ = std::make_unique<Folder>(); file_ = hf_open(path); return; }
    mapping_ = std::make_unique<Mapping>(path); file_ = gguf_open_shard(path, dialect);
}
MappedGguf::MappedGguf(const std::string & path, Raw) : mapping_(std::make_unique<Mapping>(path)) { file_.path = path; }
std::unique_ptr<MappedGguf> MappedGguf::raw(const std::string & path) {
    return std::unique_ptr<MappedGguf>(new MappedGguf(path, Raw{}));
}
MappedGguf::~MappedGguf() = default;
void MappedGguf::release_tensor(const std::string & name) const {
    const auto it = file_.tensors.find(name);
    if (it == file_.tensors.end() || replaced_.count(name) || row_stack(name)) return;
    warmed_.erase(name);
    if (folder_) {
        const auto & t = it->second;
        if (t.release) t.release();
        else if (!t.built()) folder_->shard(t.file).file.drop(t.offset, t.bytes);
        return;
    }
    const auto v = checked(it->second);
    mapping_->file.drop(size_t(v.data - mapping_->data), v.size);
}
size_t MappedGguf::warm_tensor(const std::string & name, int threads) const {
    if (row_stack(name)) return 0;  // its two tensors are warmed
    if (folder_) {
        const auto & t = file_.tensors.at(name);
        if (t.warm) return t.warm(threads);
        if (t.built()) return 0;
        const GgufBytes v = folder_->bytes(name, t, file_);  // a stored range: touch its pages
        size_t sum = 0; const size_t page = os::page_size();
        for (size_t i = 0; i < v.size; i += page) sum += size_t(uint8_t(v.data[i]));
        (void) sum; return v.size;
    }
    if (replaced_.count(name)) return 0;
    const auto v = checked(file_.tensors.at(name)); const uint64_t base = uint64_t(v.data - mapping_->data);
    const os::ReadFile file(mapping_->path);
    if (!file.ok()) return 0;
    constexpr size_t step = size_t(1) << 24; std::atomic<size_t> next{0}, done{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back([&] {
        std::vector<char> buf(step);
        for (size_t at; (at = next.fetch_add(step)) < v.size;) {
            const int64_t r = file.read_at(buf.data(), std::min(step, v.size - at), base + at);
            if (r > 0) done += size_t(r);
        }
    });
    for (auto & t : pool) t.join();
    if (done == v.size) warmed_.insert(name);
    return done;
}
os::MappedFile::SharedPages MappedGguf::shared_pages(const std::string & name) const {
    if (folder_ || replaced_.count(name)) return {};
    const GgufBytes v = tensor(name);
    return mapping_->file.shared_pages(size_t(v.data - mapping_->data), v.size);
}
void MappedGguf::advise_random(const std::string & name) const {
    if (replaced_.count(name) || row_stack(name)) return;
    warmed_.erase(name);
    if (folder_) {
        const auto & t = file_.tensors.at(name);
        if (!t.built()) folder_->shard(t.file).file.advise_random(t.offset, t.bytes);
        return;
    }
    const auto v = checked(file_.tensors.at(name));
    mapping_->file.advise_random(size_t(v.data - mapping_->data), v.size);
    on_demand_.insert(name);
}
void MappedGguf::release_pages() const {
    if (folder_) return;
    warmed_.clear();
    mapping_->file.drop(0, mapping_->size);
}
void MappedGguf::prefetch_tensor(const std::string & name) const noexcept {
    if (folder_ || replaced_.count(name)) return;
    const auto it = file_.tensors.find(name);
    if (it == file_.tensors.end() || !it->second.parts.empty()) return;
    if (it->second.offset <= mapping_->size && it->second.bytes <= mapping_->size - it->second.offset) {
        mapping_->file.prefetch(size_t(it->second.offset), size_t(it->second.bytes));
    }
}
bool MappedGguf::discard_pages() const noexcept {
    if (folder_) return true;
    warmed_.clear();
    return discard_pages({mapping_->data, mapping_->size});
}
bool MappedGguf::discard_pages(GgufBytes bytes) const noexcept {
    if (folder_) return true;
    const auto base=reinterpret_cast<uintptr_t>(mapping_->data), at=reinterpret_cast<uintptr_t>(bytes.data);
    if(at<base || at-base>mapping_->size || bytes.size>mapping_->size-(at-base))return false;
    // shared boundary pages are kept (drop rounds inward): another tensor's view may be in use concurrently
    return mapping_->file.drop(at-base, bytes.size);
}
GgufBytes MappedGguf::checked(const GgufTensor & t) const {
    if (folder_) return folder_->bytes(std::string(), t, file_);  // a stored range (named tensors go through tensor())
    if (t.offset > mapping_->size || t.bytes > mapping_->size - t.offset)
        throw std::runtime_error("GGUF mapped view exceeds file");
    return {mapping_->data + t.offset, size_t(t.bytes)};
}
void MappedGguf::replace_tensor(const std::string & name, uint32_t type, std::vector<char> bytes) {
    if (folder_) throw std::runtime_error("replace_tensor: not for a checkpoint folder: " + name);
    auto & t = file_.tensors.at(name);
    if (!t.parts.empty() || t.make) throw std::runtime_error("replace_tensor: virtual tensor " + name);
    t.type = type; t.bytes = bytes.size();
    replaced_[name] = std::move(bytes);
}
void MappedGguf::add_row_view(const std::string & name, const std::string & of, uint64_t row0, uint64_t rows) {
    if (folder_) throw std::runtime_error("add_row_view: not for a checkpoint folder: " + name);
    if (file_.tensors.count(name)) throw std::runtime_error("add_row_view: " + name + " exists");
    const auto & src = file_.tensors.at(of);
    if (src.built() || replaced_.count(of) || src.ne.size() != 2 || !rows || row0 > src.ne[1] || rows > src.ne[1] - row0)
        throw std::runtime_error("add_row_view: " + name + " is not a row range of " + of + " " + gguf_shape_string(src));
    const uint64_t row_bytes = src.bytes / src.ne[1];
    if (row_bytes * src.ne[1] != src.bytes) throw std::runtime_error("add_row_view: rows of " + of + " have no whole byte size");
    GgufTensor t = src;
    t.ne[1] = rows; t.offset = src.offset + row0 * row_bytes; t.bytes = rows * row_bytes;
    file_.tensors.emplace(name, std::move(t));
}
void MappedGguf::add_row_stack(const std::string & name, const std::string & a, const std::string & b) {
    if (folder_) throw std::runtime_error("add_row_stack: not for a checkpoint folder: " + name);
    if (file_.tensors.count(name)) throw std::runtime_error("add_row_stack: " + name + " exists");
    const auto & ta = file_.tensors.at(a), & tb = file_.tensors.at(b);
    if (ta.built() || tb.built() || replaced_.count(a) || replaced_.count(b) || ta.ne.size() != 2 || tb.ne.size() != 2 ||
        ta.type != tb.type || ta.ne[0] != tb.ne[0])
        throw std::runtime_error("add_row_stack: " + a + " " + gguf_shape_string(ta) + " and " + b + " " + gguf_shape_string(tb) + " do not stack into " + name);
    GgufTensor t = ta;
    t.ne[1] = ta.ne[1] + tb.ne[1]; t.offset = 0; t.bytes = ta.bytes + tb.bytes; t.parts = {ta, tb};
    file_.tensors.emplace(name, std::move(t));
}
std::vector<char> MappedGguf::read(const std::string & name) const {
    const auto & t = file_.tensors.at(name);
    std::vector<char> out;
    if (!row_stack(name)) { const auto v = tensor(name); out.assign(v.data, v.data + v.size); return out; }
    out.reserve(size_t(t.bytes));
    for (const auto & p : t.parts) { const auto v = checked(p); out.insert(out.end(), v.data, v.data + v.size); }
    return out;
}
GgufBytes MappedGguf::tensor(const std::string & name) const {
    if (const auto it = replaced_.find(name); it != replaced_.end()) return {it->second.data(), it->second.size()};
    const auto & t = file_.tensors.at(name);
    if (row_stack(name)) throw std::runtime_error("GGUF " + name + ": its rows lie in two tensors, no view (read)");
    if (t.rate_groups) throw std::runtime_error("GGUF " + name + ": experts at several rates (rate groups): this engine does not read them, the CUDA engine does");
    if (folder_) return folder_->bytes(name, t, file_);
    return checked(t);
}
GgufBytes MappedGguf::expert(const std::string & name, uint64_t index) const {
    const auto & tensor = file_.tensors.at(name);
    if (folder_ && tensor.make_slice) throw std::runtime_error("hf: " + name + " is built per expert (expert_owned)");
    const auto slice = gguf_expert_slice(tensor, index, name);
    if (const auto it = replaced_.find(name); it != replaced_.end())
        return {it->second.data() + (slice.offset - tensor.offset), size_t(slice.bytes)};
    return checked(slice);
}
bool MappedGguf::expert_range(const std::string & name, uint64_t index, std::string & path, uint64_t & offset, size_t & bytes) const {
    if (folder_ || replaced_.count(name)) return false;
    const GgufBytes v = expert(name, index);
    path = mapping_->path; offset = uint64_t(v.data - mapping_->data); bytes = v.size;
    return true;
}
std::pair<GgufBytes, std::shared_ptr<const void>> MappedGguf::expert_owned(const std::string & name, uint64_t index) const {
    const auto & t = file_.tensors.at(name);
    if (folder_ && t.make_slice) {
        const uint64_t n_exp = gguf_expert_count(t);
        if (!n_exp || (t.bytes % n_exp) != 0)
            throw std::runtime_error("hf: " + name + ": invalid expert slice layout");
        if (index >= n_exp)
            throw std::runtime_error("hf: " + name + ": expert index " + std::to_string(index) +
                                     " out of range (" + std::to_string(n_exp) + " experts)");
        auto buf = std::make_shared<std::vector<char>>(t.make_slice(index));
        if (buf->size() != t.bytes / n_exp) throw std::runtime_error("hf: " + name + ": expert slice size");
        return {{buf->data(), buf->size()}, buf};
    }
    return {expert(name, index), nullptr};
}
std::vector<float> MappedGguf::gather_rows(const std::string & name, const std::vector<uint64_t> & rows) const {
    const auto & t = file_.tensors.at(name);
    if (t.gather) {
        if (t.ne.size() != 2) throw std::runtime_error("GGUF row gather: not a 2-D tensor");
        for (auto row : rows) if (row >= t.ne[1]) throw std::runtime_error("GGUF row gather: row out of range (" + name + " row " + std::to_string(row) + " >= " + std::to_string(t.ne[1]) + ")");
        std::vector<float> result(rows.size() * size_t(t.ne[0]));
        t.gather(rows, result.data());
        return result;
    }
    uint64_t block, bytes;
    if (t.ne.size() != 2 || !gguf_block_layout(t.type, block, bytes) || !t.ne[0] || t.ne[0] % block)
        throw std::runtime_error("GGUF row gather: not a row-aligned 2-D tensor");
    if (t.ne[0] > uint64_t(std::numeric_limits<int64_t>::max()) ||
        t.ne[0] > std::numeric_limits<size_t>::max() / sizeof(float) ||
        rows.size() > std::numeric_limits<size_t>::max() / sizeof(float) / t.ne[0])
        throw std::runtime_error("GGUF row gather: output size overflow");
    for (auto row : rows) if (row >= t.ne[1]) throw std::runtime_error("GGUF row gather: row out of range (" + name + " row " + std::to_string(row) + " >= " + std::to_string(t.ne[1]) + ")");
    const auto data = folder_ ? tensor(name) : checked(t);  // a folder's built tensor (token embedding): built once
    const size_t stride = size_t(t.ne[0] / block * bytes);
    std::vector<float> result(rows.size() * size_t(t.ne[0]));
    if (!folder_ && on_demand_.count(name))  // rows read on demand: every row's pages asked for before the first fault waits
        for (auto row : rows) mapping_->file.advise_willneed(size_t(data.data + row * stride - mapping_->data), stride);
    const auto part = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i)
            dequantize_host(t.type, data.data + rows[i] * stride, result.data() + i * t.ne[0], int64_t(t.ne[0]));
    };
    // prefill chunks gather many scattered rows (per-layer embeddings: 16 per token) from the mapped file: split them;
    // a several-sequence decode step (np 8: ~512 per-layer rows) too, in parts of at least 64 rows (each row dequantises
    // the same way in any part, so the result does not change)
    // (hardware_concurrency reads /sys/devices/system/cpu/online: once, not at every decode step's gather)
    static const size_t cores = std::max(1u, std::thread::hardware_concurrency());
    const size_t threads = rows.size() >= 4096 ? std::min<size_t>(16, cores) : std::min<size_t>({8, cores, rows.size() / 64});
    // Hints belong to this mapping, so reopening another model at a reused address gets its own advice.
    if (!folder_ && t.bytes >= (uint64_t(1) << 30)) {
        const size_t base = size_t(data.data - mapping_->data);
        {
            std::lock_guard<std::mutex> hold(mapping_->advice_mutex);
            if (mapping_->random_tables.insert(base).second) mapping_->file.advise_random(base, data.size);
        }
        if (gather_row_hints(true, warmed_.count(name) > 0, threads, rows.size()))
            for (auto row : rows) mapping_->file.prefetch(base + size_t(row) * stride, stride);
    }
    if (threads <= 1) { part(0, rows.size()); return result; }
    std::vector<std::thread> pool;
    const size_t step = (rows.size() + threads - 1) / threads;
    for (size_t i0 = 0; i0 < rows.size(); i0 += step) pool.emplace_back(part, i0, std::min(rows.size(), i0 + step));
    for (auto & th : pool) th.join();
    return result;
}
} // namespace tqllm
