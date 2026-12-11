#pragma once

#include "fitq_codec.hpp"
#include "fitq_sha256.hpp"
#include "nlohmann/json.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fitq_test {

namespace fs = std::filesystem;
using tqllm::fitq::Sha256;

inline void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Open>
void refuses(std::string_view field, Open open) {
    try {
        open();
    } catch (const std::runtime_error & e) {
        check(std::string_view(e.what()).find(field) != std::string_view::npos,
              "expected refusal naming " + std::string(field) + ", got: " + e.what());
        return;
    }
    throw std::runtime_error("accepted invalid " + std::string(field));
}

struct TempFolder {
    fs::path path = fs::temp_directory_path() /
        ("tqllm-fitq-format-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempFolder() { check(fs::create_directory(path), "cannot create test directory"); }
    ~TempFolder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

inline std::string read(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    check(in.is_open(), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

inline void write(const fs::path & path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary);
    check(bool(out.write(bytes.data(), bytes.size())), "cannot write " + path.string());
}

template<class Data>
std::string sha256(const Data & data) {
    Sha256 sha;
    sha.update(data);
    return sha.hex();
}

struct Fixture {
    std::string prefix, text, payload;

    Fixture(std::string header, std::string bytes)
        : prefix(16, '\0'), text(std::move(header)), payload(std::move(bytes)) {
        prefix.replace(0, 5, "FITQ\1");
    }

    explicit Fixture(const fs::path & path) {
        const auto bytes = read(path);
        prefix = bytes.substr(0, 16);
        uint64_t header_size = 0;
        for (int i = 0; i < 8; ++i) header_size |= uint64_t(uint8_t(prefix[8 + i])) << (8 * i);
        text = bytes.substr(16, header_size);
        text.resize(text.find_last_not_of(' ') + 1);
        payload = bytes.substr(16 + header_size);
    }

    void save(const fs::path & path) const {
        const uint64_t header_size = ((16 + text.size() + 63) & ~uint64_t(63)) - 16;
        auto pre = prefix;
        for (int i = 0; i < 8; ++i) pre[8 + i] = char(header_size >> (8 * i));
        write(path, pre + text + std::string(header_size - text.size(), ' ') + payload);
    }

    size_t at(std::string_view marker) const {
        const auto pos = text.find(marker);
        check(pos != std::string::npos, "mutation fixture missing " + std::string(marker));
        return pos;
    }

    size_t after(std::string_view marker) const { return at(marker) + marker.size(); }

    void replace(std::string_view from, std::string_view to) {
        text.replace(at(from), from.size(), to);
    }

    void resign(bool refresh_weights = true) {
        if (refresh_weights) {
            const auto begin = after(R"("tensor_sha256":)");
            const auto tensors = after(R"(},"tensors":)");
            constexpr std::string_view weights_prefix = R"(,"weights_sha256":")";
            const auto hash_end = text.find(weights_prefix, begin);
            const auto records_end = text.rfind(R"(,"version":)");
            Sha256 weights;
            weights.update(R"({"tensor_sha256":)");
            weights.update(std::string_view(text).substr(begin, hash_end - begin));
            weights.update(R"(,"tensors":)");
            weights.update(std::string_view(text).substr(tensors, records_end - tensors));
            weights.update("}");
            text.replace(hash_end + weights_prefix.size(), 64, weights.hex());
        }
        const auto signature = after(R"("signature":")");
        text.replace(signature, 64, 64, '0');
        text.replace(signature, 64, sha256(text));
    }

    void rehash_tensor(const std::string & name) {
        const auto header = tqllm::parse_json(text);
        Sha256 hash;
        for (const auto & [_, range] : header.get("tensors")->get(name)->get("parts")->obj) {
            hash.update(std::string_view(payload).substr(size_t(range.arr[0].num), size_t(range.arr[1].num)));
        }
        text.replace(after("\"" + name + "\":\""), 64, hash.hex());
        resign();
    }

    size_t part_offset(const std::string & name, const std::string & part) const {
        const auto header = tqllm::parse_json(text);
        return size_t(header.get("tensors")->get(name)->get("parts")->get(part)->arr[0].num);
    }
};

} // namespace fitq_test
