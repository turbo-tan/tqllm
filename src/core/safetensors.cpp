#include "safetensors.hpp"
#include "nlohmann/json.hpp"

#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace tqllm {
namespace {

bool is_regular_path(const std::filesystem::path & p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec;
}

std::string slurp(const std::filesystem::path & p) {
    if (!is_regular_path(p)) throw std::runtime_error("not a regular file: " + p.string());
    std::error_code ec;
    const auto sz = std::filesystem::file_size(p, ec);
    constexpr uint64_t kMaxIndexBytes = 256ull << 20;
    if (ec || sz > kMaxIndexBytes) throw std::runtime_error("cannot read " + p.string());
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + p.string());
    std::string buf(size_t(sz), '\0');
    if (sz > 0) in.read(buf.data(), std::streamsize(sz));
    if (!in) throw std::runtime_error("truncated read: " + p.string());
    return buf;
}

void index_shard(const std::filesystem::path & file, std::map<std::string, SafeTensor> & out) {
    if (!is_regular_path(file)) throw std::runtime_error("not a regular shard file: " + file.string());
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open shard " + file.string());
    in.seekg(0, std::ios::end);
    const auto end_pos = in.tellg();
    if (end_pos < 8) throw std::runtime_error("truncated safetensors shard: " + file.string());
    const uint64_t size = uint64_t(end_pos);
    in.seekg(0, std::ios::beg);
    uint64_t n = 0;
    in.read(reinterpret_cast<char *>(&n), 8);
    if (!in || n == 0 || n > (1ull << 30) || n > size - 8)
        throw std::runtime_error("bad safetensors header: " + file.string());
    const uint64_t base = 8 + n;
    std::string header(size_t(n), '\0');
    in.read(header.data(), std::streamsize(n));
    if (!in) throw std::runtime_error("truncated safetensors header: " + file.string());

    const Json root = Parser(header).parse();
    if (root.kind != Json::Object) throw std::runtime_error("bad safetensors header root: " + file.string());
    for (const auto & [name, t] : root.obj) {
        if (name == "__metadata__" || name == "__fitq_shard_pad" || name.starts_with("__fitq_pad_")) continue;
        if (t.kind != Json::Object) throw std::runtime_error("bad tensor entry: " + name);
        const Json *dt = t.get("dtype"), *shape = t.get("shape"), *off = t.get("data_offsets");
        if (!dt || dt->kind != Json::String || !shape || shape->kind != Json::Array ||
            !off || off->kind != Json::Array || off->arr.size() != 2 ||
            off->arr[0].kind != Json::Number || off->arr[1].kind != Json::Number)
            throw std::runtime_error("bad tensor entry: " + name);
        constexpr double kMaxExactInt = 9007199254740991.0;  // 2^53 - 1
        const double d0 = off->arr[0].num, d1 = off->arr[1].num;
        if (!std::isfinite(d0) || !std::isfinite(d1) || d0 < 0.0 || d1 < d0 ||
            std::floor(d0) != d0 || std::floor(d1) != d1 ||
            d0 > kMaxExactInt || d1 > kMaxExactInt ||
            d0 > double(size - base) || d1 > double(size - base))
            throw std::runtime_error("tensor out of shard bounds: " + name);
        const uint64_t o0 = uint64_t(d0), o1 = uint64_t(d1);
        if (o1 < o0 || o1 > size - base) throw std::runtime_error("tensor out of shard bounds: " + name);
        SafeTensor st;
        st.file = file.string();
        st.dtype = dt->str;
        for (const auto & d : shape->arr) {
            if (d.kind != Json::Number || !std::isfinite(d.num) || d.num < 0.0 ||
                std::floor(d.num) != d.num || d.num > kMaxExactInt)
                throw std::runtime_error("bad tensor shape: " + name);
            st.shape.push_back(uint64_t(d.num));
        }
        st.begin = base + o0;
        st.bytes = o1 - o0;
        if (!out.emplace(name, std::move(st)).second) throw std::runtime_error("duplicate tensor: " + name);
    }
}

} // namespace

std::map<std::string, SafeTensor> safetensors_index(const std::filesystem::path & dir) {
    std::map<std::string, SafeTensor> out;
    const auto model_idx = dir / "model.safetensors.index.json";
    const auto consol_idx = dir / "consolidated.safetensors.index.json";
    const auto index = is_regular_path(model_idx) ? model_idx
                     : (is_regular_path(consol_idx) ? consol_idx : std::filesystem::path{});
    if (!index.empty()) {
        const Json root = Parser(slurp(index)).parse();
        if (root.kind != Json::Object) throw std::runtime_error("bad safetensors index: " + index.string());
        const Json * map = root.get("weight_map");
        if (!map || map->kind != Json::Object) throw std::runtime_error("index without weight_map: " + index.string());
        std::set<std::string> shards;
        for (const auto & [name, file] : map->obj) {
            if (file.kind != Json::String || file.str.empty() || file.str.find('\0') != std::string::npos)
                throw std::runtime_error("bad weight_map shard for " + name + " in " + index.string());
            const std::filesystem::path rel(file.str);
            if (rel.is_absolute() || rel.has_root_name() || rel.has_root_directory())
                throw std::runtime_error("unsafe shard path '" + file.str + "' in " + index.string());
            const std::filesystem::path norm = rel.lexically_normal();
            if (norm.empty() || norm == ".")
                throw std::runtime_error("unsafe shard path '" + file.str + "' in " + index.string());
            std::filesystem::path cur = dir;
            const auto parent = norm.parent_path();
            for (const auto & comp : norm) {
                if (comp == "..")
                    throw std::runtime_error("unsafe shard path '" + file.str + "' in " + index.string());
            }
            if (!parent.empty()) {
                for (const auto & comp : parent) {
                    cur /= comp;
                    std::error_code ec;
                    if (std::filesystem::is_symlink(cur, ec))
                        throw std::runtime_error("unsafe symlinked shard directory '" + file.str + "' in " + index.string());
                }
            }
            shards.insert(norm.string());
        }
        for (const auto & s : shards) index_shard(dir / s, out);
    } else if (is_regular_path(dir / "model.safetensors")) {
        index_shard(dir / "model.safetensors", out);
    } else if (is_regular_path(dir / "consolidated.safetensors")) {
        index_shard(dir / "consolidated.safetensors", out);
    } else {
        index_shard(dir / "model.safetensors", out);
    }
    return out;
}

std::map<std::string, SafeTensor> safetensors_index_file(const std::filesystem::path & file) {
    std::map<std::string, SafeTensor> out;
    index_shard(file, out);
    return out;
}

std::vector<char> safetensors_read(const SafeTensor & t) {
    std::ifstream in(t.file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open shard " + t.file);
    std::vector<char> buf(size_t(t.bytes));
    in.seekg(std::streamoff(t.begin));
    in.read(buf.data(), std::streamsize(t.bytes));
    if (!in) throw std::runtime_error("failed reading tensor from " + t.file);
    return buf;
}

} // namespace tqllm
