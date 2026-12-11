#include "fitq_file.hpp"
#include "fitq_bits.hpp"
#include "fitq_codec.hpp"
#include "fitq_json.hpp"
#include "fitq_sha256.hpp"
#include "platform/os_file.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <initializer_list>
#include <limits>

namespace tqllm::fitq {
namespace {

namespace fs = std::filesystem;
using detail::Json;
using detail::load_le;
using detail::refuse;
using Keys = std::initializer_list<std::string_view>;

const Json & member(const Json & object, std::string_view key, std::string_view parent) {
    const auto it = object.members.find(key);
    if (it == object.members.end()) refuse(std::string(parent) + "." + std::string(key), "missing key");
    return it->second;
}

void require_type(const Json & node, Json::Type type, std::string_view field) {
    if (node.type != type) refuse(field, "wrong JSON type");
}

template<class Int>
Int integer(const Json & node, std::string_view field) {
    require_type(node, Json::integer, field);
    Int value;
    const auto result = std::from_chars(node.raw.data(), node.raw.data() + node.raw.size(), value);
    if (result.ec != std::errc{}) refuse(field, "integer out of range");
    return value;
}

const std::string & digest(const Json & node, std::string_view field) {
    require_type(node, Json::string, field);
    if (node.text.size() != 64 || !std::ranges::all_of(node.text, [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        })) refuse(field, "expected 64 lowercase hex digits");
    return node.text;
}

DrafterTarget parse_drafter_target(const Json & drafter) {
    constexpr std::string_view field = "meta.drafter.target";
    require_type(drafter, Json::object, "meta.drafter");
    const auto & target = member(drafter, "target", "meta.drafter");
    require_type(target, Json::object, field);
    const auto & model_type = member(target, "model_type", field);
    require_type(model_type, Json::string, "meta.drafter.target.model_type");
    if (model_type.text.empty()) refuse("meta.drafter.target.model_type", "expected a non-empty string");
    DrafterTarget result{
        model_type.text,
        digest(member(target, "config_sha256", field), "meta.drafter.target.config_sha256"),
        std::nullopt,
    };
    if (const auto it = target.members.find("weights_sha256"); it != target.members.end()) {
        result.weights_sha256 = digest(it->second, "meta.drafter.target.weights_sha256");
    }
    return result;
}

size_t product(size_t a, size_t b, std::string_view field) {
    if (a && b > std::numeric_limits<size_t>::max() / a) refuse(field, "part size overflow");
    return a * b;
}

bool fitq_suffix(const fs::path & path) { return path.filename().string().ends_with(".fitq"); }

fs::path find_file(const fs::path & path) try {
    if (!fs::is_directory(path)) {
        if (!fitq_suffix(path)) refuse("path", "expected a .fitq file or a folder");
        if (!fs::is_regular_file(path)) refuse("path", "expected a regular .fitq file");
        return fs::absolute(path);
    }
    fs::path file;
    for (const auto & entry : fs::directory_iterator(path)) {
        if (!fitq_suffix(entry.path()) || !entry.is_regular_file()) continue;
        if (!file.empty()) refuse("folder " + path.string(), "multiple .fitq files");
        file = entry.path();
    }
    if (file.empty()) refuse("folder " + path.string(), "no .fitq file");
    return fs::absolute(file);
} catch (const fs::filesystem_error & e) {
    refuse("FITQ path " + path.string(), e.code().message());
}

std::string_view header_text(const os::MappedFile & file) {
    if (file.size() < 16) refuse("prefix", "shorter than 16 bytes");
    if (std::string_view(file.data(), 4) != "FITQ") refuse("magic", "expected FITQ");
    const auto * bytes = reinterpret_cast<const uint8_t *>(file.data());
    if (load_le<uint32_t>(bytes + 4) != 1) refuse("container version", "expected 1");
    const uint64_t length = load_le<uint64_t>(bytes + 8);
    if (length > file.size() - 16 || (length + 16) % 64 != 0) {
        refuse("header length", "out of file or payload start is not 64-byte aligned");
    }
    return {file.data() + 16, size_t(length)};
}

Record common_record(const std::string & name, const Json & node, const fs::path & path,
                     size_t payload_start, Bytes payload) {
    const std::string field = "tensors." + name;
    require_type(node, Json::object, field);
    const auto get = [&](std::string_view key, Json::Type type) -> const Json & {
        const auto & value = member(node, key, field);
        require_type(value, type, field + "." + std::string(key));
        return value;
    };
    Record record;
    record.name = name;
    record.kind = get("kind", Json::string).text;
    record.role = get("role", Json::string).text;
    record.layer = integer<int64_t>(member(node, "layer", field), field + ".layer");
    for (const auto & dim : get("shape", Json::array).elements) {
        record.shape.push_back(integer<size_t>(dim, field + ".shape"));
    }
    for (const auto & [key, part] : get("parts", Json::object).members) {
        const auto part_field = field + ".parts." + key;
        if (part.type != Json::array || part.elements.size() != 2) refuse(part_field, "expected [offset, nbytes]");
        const auto offset = integer<size_t>(part.elements[0], part_field + ".offset");
        const auto bytes = integer<size_t>(part.elements[1], part_field + ".nbytes");
        if (offset > payload.size() || bytes == 0 || bytes > payload.size() - offset) {
            refuse(part_field, "empty part or byte range out of file");
        }
        record.parts.try_emplace(key, path, payload_start + offset, payload.subspan(offset, bytes));
    }
    return record;
}

// Check offsets in canonical (decoded key) order, including for unknown records.
void check_layout(const Record & record, size_t payload_start, Bytes payload, size_t & end) {
    for (const auto & [key, part] : record.parts) {
        const auto offset = size_t(part.offset() - payload_start);
        const auto part_field = "tensors." + record.name + ".parts." + key;
        const size_t gap = (64 - end % 64) % 64;
        if (offset < end || offset - end != gap) refuse(part_field, "misaligned, overlapping or out of order");
        if (std::ranges::any_of(payload.subspan(end, gap), [](uint8_t b) { return b != 0; })) {
            refuse(part_field, "non-zero gap bytes");
        }
        end = offset + part.size();
    }
}

struct UnknownRecord { std::string reason; };

[[noreturn]] void unknown(std::string_view key, std::string_view why) {
    throw UnknownRecord{std::string(key) + ": " + std::string(why)};
}

void check_keys(const Json & node, std::string_view field, Keys extra) {
    const Keys common = {"kind", "layer", "parts", "role", "shape"};
    for (const auto & [key, _] : node.members) {
        if (std::ranges::find(common, key) == common.end() && std::ranges::find(extra, key) == extra.end()) {
            unknown(key, "key not defined for kind");
        }
    }
    for (auto key : extra) member(node, key, field);
}

using PartSizes = std::initializer_list<std::pair<std::string_view, size_t>>;

void check_parts(const Record & record, std::string_view field, PartSizes expected) {
    for (const auto & [key, _] : record.parts) {
        if (std::ranges::none_of(expected, [&](const auto & part) { return part.first == key && part.second > 0; })) {
            unknown("parts." + key, "part not defined for kind");
        }
    }
    for (const auto & [key, size] : expected) {
        if (size == 0) continue; // absent optional out_signs
        const auto it = record.parts.find(key);
        if (it == record.parts.end() || it->second.size() != size) {
            refuse(std::string(field) + ".parts." + std::string(key), "missing or wrong nbytes");
        }
    }
}

size_t block_size(const Json & node, size_t dim, std::string_view field) {
    const auto block = integer<size_t>(node, field);
    if (!std::has_single_bit(block) || dim % block != 0) refuse(field, "expected a power of two dividing dimension");
    return block;
}

size_t item_bytes(std::string_view dtype) {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") return 2;
    if (dtype == "U32" || dtype == "I32" || dtype == "F32") return 4;
    if (dtype == "U64" || dtype == "I64" || dtype == "F64") return 8;
    unknown("dtype", "unknown dtype " + std::string(dtype));
}

const CodeType & check_code(Record & record, const Json & node, const std::string & field) {
    const auto & code = member(node, "code", field);
    require_type(code, Json::string, field + ".code");
    const auto * type = find_code(code.text);
    if (!type) unknown("code", "unknown code type " + code.text);
    record.code = code.text;
    const auto & effort = member(node, "effort", field);
    require_type(effort, Json::string, field + ".effort");
    record.effort = effort.text;
    for (const auto & [key, expected] : {std::pair{"L", type->state_bits}, {"kS", type->step_bits}, {"V", 4u}}) {
        if (integer<unsigned>(member(node, key, field), field + "." + key) != expected) {
            refuse(field + "." + key, "does not match code constant");
        }
    }
    const auto & centre = member(node, "centre", field);
    require_type(centre, Json::real, field + ".centre");
    if (centre.number != type->centre) refuse(field + ".centre", "does not match code constant");
    record.centre = type->centre;
    const auto & unit = member(node, "unit", field);
    require_type(unit, Json::real, field + ".unit");
    if (unit.number <= 0 || unit.number > std::numeric_limits<float>::max() || float(unit.number) != unit.number) {
        refuse(field + ".unit", "expected a positive, exact fp32 value");
    }
    record.unit = float(unit.number);
    return *type;
}

void check_record(Record & record, const Json & node, bool is_head) {
    const std::string field = "tensors." + record.name;
    const auto & shape = record.shape;
    const auto & kind = record.kind;
    if (kind == "exact") {
        check_keys(node, field, {"dtype"});
        const auto & dtype = member(node, "dtype", field);
        require_type(dtype, Json::string, field + ".dtype");
        record.dtype = dtype.text;
        size_t bytes = item_bytes(record.dtype);
        for (auto dim : shape) {
            if (dim == 0) refuse(field + ".shape", "exact tensors must have at least one element");
            bytes = product(bytes, dim, field + ".shape");
        }
        check_parts(record, field, {{"data", bytes}});
        return;
    }
    if (kind == "signs") {
        check_keys(node, field, {"n", "block"});
        const auto count = integer<size_t>(member(node, "n", field), field + ".n");
        if (!count || shape.size() != 1 || shape[0] != count) refuse(field + ".n", "must equal positive shape[0]");
        record.block = block_size(member(node, "block", field), count, field + ".block");
        check_parts(record, field, {{"bits", detail::sign_bytes(count)}});
        return;
    }

    const bool matrix = kind == "packed" || kind == "plain8";
    const CodeType * code = nullptr;
    if (kind == "packed") {
        check_keys(node, field, {"L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "unit"});
        code = &check_code(record, node, field);
    } else if (kind == "packedrow") {
        check_keys(node, field, {"L", "V", "centre", "code", "effort", "kS", "unit"});
        code = &check_code(record, node, field);
    } else if (kind == "plain8") {
        check_keys(node, field, {"rot_in", "rot_out", "sign_in"});
    } else if (kind == "int8row") {
        check_keys(node, field, {});
    } else {
        unknown("kind", "unknown kind " + kind);
    }

    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) refuse(field + ".shape", "expected a positive 2D shape");
    const size_t rows = shape[0], width = shape[1];
    if (matrix) {
        if (rows % 16 || width % 16) {
            if (is_head && width % 16)
                refuse(field + ".shape", "FITQ: invalid cols (head width " + std::to_string(width) + " must be a multiple of 16)");
            refuse(field + ".shape", "matrix dimensions must be multiples of 16");
        }
        record.rot_in = block_size(member(node, "rot_in", field), width, field + ".rot_in");
        record.rot_out = block_size(member(node, "rot_out", field), rows, field + ".rot_out");
        const auto & sign = member(node, "sign_in", field);
        if (sign.type == Json::string && record.rot_in > 1) record.sign_in = sign.text;
        else if (sign.type != Json::null || record.rot_in != 1) refuse(field + ".sign_in", "must be null iff rot_in is 1");
        const size_t row_bytes = code ? product(width / 16, ring_bytes(*code, 256), field + ".shape") : width;
        const size_t weight_bytes = product(code ? rows / 16 : rows, row_bytes, field + ".shape");
        check_parts(record, field, {
            {"s_row", product(rows, 2, field + ".shape")},
            {"out_signs", record.rot_out > 1 ? detail::sign_bytes(rows) : 0},
            {code ? "streams" : "u8", weight_bytes},
        });
    } else {
        if (code && width % 32 != 0) refuse(field + ".shape", "packedrow width must be a multiple of 32");
        const size_t row_bytes = code ? row_stream_bytes(*code, width) : width;
        check_parts(record, field, {
            {"scale", product(rows, 2, field + ".shape")},
            {code ? "streams" : "u8", product(rows, row_bytes, field + ".shape")},
        });
    }
}

void verify_values(const Record & record) {
    const std::string field = "tensors." + record.name + ".parts.";
    for (const auto & [key, part] : record.parts) {
        const auto bytes = part.view();
        if (key == "scale" || key == "s_row") {
            for (size_t i = 0; i < bytes.size(); i += 2) {
                if (!detail::valid_row_scale(load_le<uint16_t>(bytes.data() + i))) {
                    refuse(field + key, "non-finite or zero row scale");
                }
            }
        } else if (key == "bits" || key == "out_signs") {
            if (!detail::zero_sign_padding(bytes, record.shape[0])) refuse(field + key, "non-zero unused sign bits");
        } else if (key == "data" && record.dtype == "BOOL") {
            if (std::ranges::any_of(bytes, [](uint8_t b) { return b > 1; })) refuse(field + key, "invalid BOOL byte");
        } else if (key == "streams" && record.kind == "packedrow") {
            const auto & code = *find_code(record.code);
            const size_t width = record.shape[1], tail = width % 256;
            if (tail == 0 || (tail / 4 * (code.step_bits - 4 * code.fine_bits)) % 32 == 0) continue;
            const size_t stride = row_stream_bytes(code, width);
            const size_t tail_bytes = ring_bytes(code, tail);
            for (size_t start = 0; start < bytes.size(); start += stride) {
                if (!detail::zero_ring_padding(code, bytes.subspan(start + stride - tail_bytes, tail_bytes), tail)) {
                    refuse(field + key, "non-zero packedrow tail pad bits");
                }
            }
        }
    }
}

} // namespace

bool is_fitq_source(const fs::path & path) {
    std::error_code ec;
    if (fitq_suffix(path) && fs::is_regular_file(path, ec)) return true;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entry_error;
        if (fitq_suffix(it->path()) && it->is_regular_file(entry_error)) return true;
    }
    return false;
}

fs::path fitq_folder(const fs::path & path) { return find_file(path).parent_path(); }

File::File(const fs::path & path, OpenOptions options)
    : path_(find_file(path)) {
    const auto utf8 = path_.u8string();
    mapping_ = std::make_unique<os::MappedFile>(std::string(utf8.begin(), utf8.end()));
    auto text = header_text(*mapping_);
    const size_t payload_start = 16 + text.size();
    const auto last = text.find_last_not_of(' ');
    if (last == std::string_view::npos || text.size() - last - 1 >= 64) refuse("header padding", "not minimal");
    text.remove_suffix(text.size() - last - 1);
    const auto root = detail::parse_header(text);
    require_type(root, Json::object, "header");
    const auto & format = member(root, "format", "header");
    const auto & meta = member(root, "meta", "header");
    const auto & tensors = member(root, "tensors", "header");
    if (root.members.size() != 4) refuse("header keys", "expected format, meta, tensors and version only");
    if (format.type != Json::string || format.text != "FITQ") refuse("format", "expected FITQ");
    if (integer<unsigned>(member(root, "version", "header"), "version") != 1) refuse("version", "expected 1");
    require_type(tensors, Json::object, "tensors");
    if (tensors.members.empty()) refuse("tensors", "empty");
    require_type(meta, Json::object, "meta");
    for (const auto * key : {"sizes", "stats"}) {
        if (meta.members.contains(key)) refuse(std::string("meta.") + key, "not allowed in the 1.0 header form");
    }
    const auto & names = member(meta, "names", "meta");
    require_type(names, Json::object, "meta.names");
    if (names.members.size() != 4) refuse("meta.names", "expected exactly embedding, experts, head and layers");
    for (const auto * key : {"embedding", "experts", "head", "layers"}) {
        const auto & value = member(names, key, "meta.names");
        if (value.type != Json::string || value.text.empty()) {
            refuse(std::string("meta.names.") + key, "expected a non-empty string");
        }
        names_.emplace(key, value.text);
    }

    const Bytes payload(reinterpret_cast<const uint8_t *>(mapping_->data()) + payload_start, size() - payload_start);
    const auto & head = names_.at("head");
    size_t end = 0;
    for (const auto & [name, node] : tensors.members) {
        auto record = common_record(name, node, path_, payload_start, payload);
        // Check the expected parts first so a missing or short part is blamed
        // directly, before it causes a layout error on the next part.
        try {
            check_record(record, node, name == head);
        } catch (const UnknownRecord & e) {
            skipped_.emplace(name, e.reason);
        }
        check_layout(record, payload_start, payload, end);
        records_.emplace(name, std::move(record));
    }
    if (end != payload.size()) refuse("file size", "trailing bytes after last part");

    const auto & signature = member(meta, "signature", "meta");
    const auto & signature_hex = digest(signature, "meta.signature");
    constexpr std::string_view marker = R"("signature":")";
    const size_t digits = size_t(signature.raw.data() - text.data()) + 1;
    const size_t marker_pos = text.find(marker);
    if (marker_pos == std::string_view::npos || marker_pos + marker.size() != digits ||
        text.find(marker, digits) != std::string_view::npos) {
        refuse("meta.signature", "expected exactly one signature marker");
    }
    Sha256 header_hash;
    header_hash.update(text.substr(0, digits));
    header_hash.update(std::string(64, '0'));
    header_hash.update(text.substr(digits + 64));
    if (header_hash.hex() != signature_hex) refuse("meta.signature", "SHA-256 mismatch");

    const auto & hashes = member(meta, "tensor_sha256", "meta");
    require_type(hashes, Json::object, "meta.tensor_sha256");
    if (hashes.members.size() != records_.size()) refuse("meta.tensor_sha256", "expected exactly the tensor names");
    weights_sha256_ = digest(member(meta, "weights_sha256", "meta"), "meta.weights_sha256");
    Sha256 weights_hash;
    weights_hash.update(R"({"tensor_sha256":)");
    weights_hash.update(hashes.raw);
    weights_hash.update(R"(,"tensors":)");
    weights_hash.update(tensors.raw);
    weights_hash.update("}");
    if (weights_hash.hex() != weights_sha256_) refuse("meta.weights_sha256", "SHA-256 mismatch");

    if (const auto sources = meta.members.find("source_files"); sources != meta.members.end()) {
        require_type(sources->second, Json::object, "meta.source_files");
        for (const auto & [name, entry] : sources->second.members) {
            const std::string field = "meta.source_files." + name;
            if (name.empty() || name == "." || name == ".." || name.ends_with(".fitq") ||
                name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") !=
                    std::string::npos) {
                refuse(field, "expected a plain non-.fitq file name");
            }
            require_type(entry, Json::object, field);
            if (entry.members.size() != 2) refuse(field, "expected exactly bytes and sha256");
            source_files_.emplace(name, SourceFile{integer<uint64_t>(member(entry, "bytes", field), field + ".bytes"),
                                                  digest(member(entry, "sha256", field), field + ".sha256")});
        }
    }

    for (const auto & [name, _] : records_) {
        digest(member(hashes, name, "meta.tensor_sha256"), "meta.tensor_sha256." + name);
    }
    for (const auto & [name, reason] : skipped_) {
        if (!options.needs_record || options.needs_record(name)) refuse("tensors." + name, reason);
    }
    for (const auto & [name, record] : records_) {
        if (!record.sign_in || skipped_.contains(name)) continue;
        const std::string field = "tensors." + name + ".sign_in";
        const auto & sign_name = *record.sign_in;
        if (const auto skipped = skipped_.find(sign_name); skipped != skipped_.end()) {
            refuse(field, sign_name + ": " + skipped->second);
        }
        const auto it = records_.find(sign_name);
        if (it == records_.end() || it->second.kind != "signs") {
            refuse(field, "does not name a signs record: " + sign_name);
        }
        if (it->second.shape[0] != record.shape[1] || it->second.block != record.rot_in) {
            refuse(field, sign_name + ": n or block does not match the matrix");
        }
    }
    if (options.verify_payload) {
        for (const auto & [name, record] : records_) {
            Sha256 hash;
            for (const auto & [_, part] : record.parts) hash.update(part.view());
            if (hash.hex() != hashes.members.at(name).text) refuse("meta.tensor_sha256." + name, "SHA-256 mismatch");
            if (!skipped_.contains(name)) verify_values(record);
        }
    }
    for (const auto & [name, _] : skipped_) records_.erase(name);
    for (const auto & [key, value] : meta.members) meta_.emplace(key, value.raw);
    if (const auto it = meta.members.find("drafter"); it != meta.members.end()) {
        try {
            drafter_target_ = parse_drafter_target(it->second);
        } catch (const std::runtime_error & e) {
            drafter_error_ = e.what(); // Defer the section 4.2.4 refusal until pairing fields are requested.
        }
    }
}

File::~File() = default;

size_t File::size() const { return mapping_->size(); }

const Record & File::record(std::string_view name) const {
    if (const auto it = records_.find(name); it != records_.end()) return it->second;
    const auto skipped = skipped_.find(name);
    refuse("tensors." + std::string(name), skipped != skipped_.end() ? skipped->second : "no such record");
}

Bytes Record::part(std::string_view key) const {
    if (const auto it = parts.find(key); it != parts.end()) return it->second.view();
    refuse("tensors." + name + ".parts." + std::string(key), "no such part");
}

std::optional<std::string_view> File::meta_json(std::string_view key) const {
    if (const auto it = meta_.find(key); it != meta_.end()) return it->second;
    return std::nullopt;
}

std::optional<DrafterTarget> File::drafter_target() const {
    if (!drafter_error_.empty()) throw std::runtime_error(drafter_error_);
    return drafter_target_;
}

std::string File::read_source_file(std::string_view name) const {
    const std::string field = "meta.source_files." + std::string(name);
    const auto it = source_files_.find(name);
    if (it == source_files_.end()) refuse(field, "not listed");
    const auto path = path_.parent_path() / it->first;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec))
        refuse(field, (ec && ec != std::errc::no_such_file_or_directory) ? ec.message() : "missing or not a regular file");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) refuse(field, "cannot open");
    const auto bytes = in.tellg();
    if (bytes < 0 || uint64_t(bytes) != it->second.bytes ||
        uint64_t(bytes) > std::string{}.max_size() || uint64_t(bytes) > uint64_t(std::numeric_limits<std::streamsize>::max())) {
        refuse(field + ".bytes", "wrong size or cannot size the file");
    }
    std::string contents(size_t(bytes), '\0');
    in.seekg(0);
    if (!in.read(contents.data(), std::streamsize(bytes)) || in.peek() != std::char_traits<char>::eof() || in.bad()) {
        refuse(field, "cannot read expected number of bytes");
    }
    Sha256 hash;
    hash.update(contents);
    if (hash.hex() != it->second.sha256) refuse(field + ".sha256", "SHA-256 mismatch");
    return contents;
}

} // namespace tqllm::fitq
