#include "fitq_file.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "fitq_fixture.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

using namespace fitq_test;
using tqllm::fitq::File;

void container(const fs::path & vectors) {
    const auto path = vectors / "rows.fitq";
    const File rows(path, {.verify_payload = true});
    const auto & record = rows.record("golden.rows_t2_d416.weight");
    check(record.kind == "packedrow" && record.code == "t2" &&
          record.shape == std::vector<size_t>{6, 416} && record.role == "table" &&
          record.layer == -1 && record.part("scale").size() == 12, "rows record");
    check(rows.source_files().empty(), "standalone vector has no source files");
    const File ends(vectors / "ends.fitq", {.verify_payload = true});
    const auto & head = ends.record("lm_head.weight");
    check(head.rot_in == 256 && head.rot_out == 1 && head.sign_in == "HEAD.in.lm_head" &&
          ends.record(*head.sign_in).kind == "signs", "head rotation and sign record");

    const TempFolder temp;
    const auto out = temp.path / "model.fitq";
    const auto uppercase = temp.path / "ignored.FITQ";
    fs::copy_file(path, uppercase);
    refuses("path", [&] { File upper(uppercase); });
    refuses("folder", [&] { File empty(temp.path); });
    fs::copy_file(path, out);
    check(File(temp.path).records().size() == rows.records().size(), "open single-file folder");
    fs::copy_file(path, temp.path / "other.fitq");
    refuses("folder", [&] { File ambiguous(temp.path); });

    const Fixture original(path);
    const auto corrupt = [&](std::string_view field, const auto & edit, bool verify_payload = false) {
        auto f = original;
        edit(f);
        f.save(out);
        refuses(field, [&] { File bad(out, {.verify_payload = verify_payload}); });
    };
    corrupt("magic", [](Fixture & f) { f.prefix[0] = 'X'; });
    corrupt("container version", [](Fixture & f) { f.prefix[4] = 2; });
    corrupt("header JSON", [](Fixture & f) { f.text.insert(1, " "); });
    corrupt("duplicate key", [](Fixture & f) { f.text.insert(1, R"("format":"FITQ",)"); });
    corrupt("order", [](Fixture & f) { f.text.insert(1, R"("zz":0,)"); });
    corrupt("header keys", [](Fixture & f) { f.text.insert(f.text.size() - 1, R"(,"zz":0)"); });
    corrupt("version", [](Fixture & f) { f.text.replace(f.text.size() - 2, 1, "2"); });
    corrupt("parts.streams", [](Fixture & f) {
        f.text.replace(f.after(R"("streams":[)"), 2, "65");
    });
    corrupt("parts.streams", [](Fixture & f) {
        f.text.replace(f.after(R"("streams":[)"), 2, "0");
    });
    corrupt("gap", [](Fixture & f) { f.payload[12] = '\1'; });
    corrupt("file size", [](Fixture & f) { f.payload.push_back('\0'); });
    corrupt("out of file", [](Fixture & f) { f.payload.pop_back(); });
    auto invalid_length = read(path);
    invalid_length[8] ^= 1;
    write(out, invalid_length);
    refuses("header length", [&] { File bad(out); });
    invalid_length[8] ^= 1;
    invalid_length[15] = char(0xff);
    write(out, invalid_length);
    refuses("header length", [&] { File bad(out); });
    corrupt("meta.signature", [](Fixture & f) {
        char & digit = f.text[f.after(R"("signature":")")];
        digit = digit == '0' ? '1' : '0';
    });
    corrupt("meta.weights_sha256", [](Fixture & f) {
        char & digit = f.text[f.after(R"("weights_sha256":")")];
        digit = digit == '0' ? '1' : '0';
        f.resign(false);
    });
    corrupt("meta.tensor_sha256.golden.rows_t2_d416.weight", [](Fixture & f) { f.payload[64] ^= 1; }, true);

    auto f = original;
    f.text.insert(f.after(R"("meta":{)"),
                  R"("canon":{"\ue000":118.0,"\ud800\udc00":[-0.0,0.0001,1e-05,1e+16,5e-324,1000000000000000.0,123456789012345678901234567890]},)");
    f.resign();
    f.save(out);
    check(File(out).records().size() == rows.records().size(), "canonical reals, Unicode key order and wide integers");
    const auto canonical = f;
    for (const auto & [from, to] : {std::pair{"118.0", "118.00"}, {"-0.0", "-0"}, {"1e-05", "1e-5"},
                                 {"1e+16", "10000000000000000.0"}, {R"(\ue000)", R"(\uE000)"}}) {
        f = canonical;
        f.text.replace(f.at(from), std::string_view(from).size(), to);
        f.save(out);
        refuses("header JSON", [&] { File bad(out); });
    }

    f = original;
    constexpr std::string_view abc_hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    f.text.insert(f.at(R"("tensor_sha256":)"),
                  R"("source_files":{"config.json":{"bytes":3,"sha256":")" + std::string(abc_hash) +
                  R"("},"unused.json":{"bytes":3,"sha256":")" + std::string(abc_hash) + R"("}},)");
    f.resign();
    f.save(out);
    {
        const File sources(out);
        check(sources.source_files().size() == 2, "list used and unused sources");
        refuses("meta.source_files.config.json", [&] { sources.read_source_file("config.json"); });
        write(temp.path / "config.json", "abc");
        check(sources.read_source_file("config.json") == "abc", "verify used source");
        write(temp.path / "config.json", "ab");
        refuses("meta.source_files.config.json.bytes", [&] { sources.read_source_file("config.json"); });
        write(temp.path / "config.json", "abd");
        refuses("meta.source_files.config.json.sha256", [&] { sources.read_source_file("config.json"); });
    }
    f.text.replace(f.after(R"("source_files":{")"), 11, "../config.json");
    f.resign();
    f.save(out);
    refuses("meta.source_files", [&] { File bad(out); });

    f = original;
    constexpr std::string_view needed = "golden.rows_t2_d416.weight";
    f.text.replace(f.after(R"("kind":")"), 9, "future");
    f.resign();
    f.save(out);
    refuses("tensors.golden.rows_t2_d416.weight: kind", [&] { File bad(out); });
    const tqllm::fitq::OpenOptions subset{
        .verify_payload = true,
        .needs_record = [&](std::string_view name) { return name != needed; },
    };
    {
        const File filtered(out, subset);
        check(filtered.skipped_records().size() == 1 && filtered.skipped_records().contains(needed),
              "report skipped unknown record");
        refuses("tensors.golden.rows_t2_d416.weight: kind", [&] { filtered.record(needed); });
    }
    f.payload[64] ^= 1;
    f.save(out);
    refuses("meta.tensor_sha256.golden.rows_t2_d416.weight", [&] { File bad(out, subset); });

    f = Fixture(vectors / "ends.fitq");
    f.text.replace(f.after(R"("kind":")"), 5, "future");
    f.resign();
    f.save(out);
    refuses("tensors.lm_head.weight.sign_in: HEAD.in.lm_head", [&] {
        File bad(out, {.needs_record = [](std::string_view) { return false; }});
    });
}

void unreadable_folder(const fs::path & vectors) {
    const TempFolder tmp;
    fs::copy_file(vectors / "rows.fitq", tmp.path / "model.fitq");
    check(File(tmp.path).records().size() == 10, "readable folder control");
    struct RestorePermissions {
        const fs::path & path;
        ~RestorePermissions() {
            std::error_code ignored;
            fs::permissions(path, fs::perms::owner_all, ignored);
        }
    } restore{tmp.path};
    std::error_code error;
    fs::permissions(tmp.path, fs::perms::none, error);
    if (error) return; // Permission changes may be unsupported on this filesystem.
    fs::directory_iterator probe(tmp.path, error);
    if (!error) return; // Privileged readers and filesystems without POSIX permissions may still list it.

    try {
        File bad(tmp.path);
    } catch (const fs::filesystem_error &) {
        throw std::runtime_error("unreadable folder leaked a filesystem_error");
    } catch (const std::runtime_error & e) {
        const std::string_view message = e.what();
        check(message.find(tmp.path.string()) != std::string_view::npos, "folder error omits the path");
        check(message.find(error.message()) != std::string_view::npos, "folder error omits the OS reason");
        return;
    }
    throw std::runtime_error("accepted unreadable folder");
}

Fixture single_tensor(std::string_view record, std::string payload) {
    const std::string zero(64, '0');
    Fixture f(R"({"format":"FITQ","meta":{"names":{"embedding":"emb","experts":"exp","head":"out","layers":"l."},)"
              R"("signature":")" + zero + R"(","snapshot":"1.0","tensor_sha256":{"test":")" + zero +
              R"("},"weights_sha256":")" + zero + R"("},"tensors":{"test":)" + std::string(record) +
              R"(},"version":1})", std::move(payload));
    f.rehash_tensor("test");
    return f;
}

enum class Seal { all, header, none };

struct HeaderRefusal {
    std::string_view label, field, from, to;
    Seal seal = Seal::all;
};

void header_refusals(const Fixture & control, const fs::path & path, std::span<const HeaderRefusal> cases) {
    control.save(path);
    check(!File(path, {.verify_payload = true}).records().empty(), "signed positive control");
    for (const auto & test : cases) {
        auto f = control;
        f.replace(test.from, test.to);
        if (test.seal != Seal::none) f.resign(test.seal == Seal::all);
        f.save(path);
        try {
            refuses(test.field, [&] { File bad(path); });
        } catch (const std::runtime_error & e) {
            throw std::runtime_error(std::string(test.label) + ": " + e.what());
        }
    }
}

void record_refusals(const fs::path & vectors) {
    const TempFolder tmp;
    const auto path = tmp.path / "record.fitq";
    const Fixture rows(vectors / "rows.fitq"), ends(vectors / "ends.fitq");
    const HeaderRefusal packedrow_cases[] = {
        {"unit type", "tensors.golden.rows_t2_d416.weight.unit: wrong JSON type", "0.01878814958035946", "1"},
        {"unit positive", "tensors.golden.rows_t2_d416.weight.unit", "0.01878814958035946", "-1.0"},
        {"unit fp32", "tensors.golden.rows_t2_d416.weight.unit", "0.01878814958035946", "0.1"},
        {"unit range", "tensors.golden.rows_t2_d416.weight.unit", "0.01878814958035946", "1e+40"},
        {"centre type", "tensors.golden.rows_t2_d416.weight.centre: wrong JSON type",
                       R"("centre":126.35546875)", R"("centre":126)"},
        {"centre constant", "tensors.golden.rows_t2_d416.weight.centre", R"("centre":126.35546875)", R"("centre":126.0)"},
        {"L constant", "tensors.golden.rows_t2_d416.weight.L", R"("L":32)", R"("L":31)"},
        {"kS constant", "tensors.golden.rows_t2_d416.weight.kS", R"("kS":8)", R"("kS":9)"},
        {"V constant", "tensors.golden.rows_t2_d416.weight.V", R"("V":4)", R"("V":8)"},
        {"missing kind key", "tensors.golden.rows_t2_d416.weight.effort", R"("effort":"1x",)", ""},
        {"layer type", "tensors.golden.rows_t2_d416.weight.layer", R"("layer":-1)", R"("layer":-1.0)"},
        {"role type", "tensors.golden.rows_t2_d416.weight.role", R"("role":"table")", R"("role":null)"},
        {"rank", "tensors.golden.rows_t2_d416.weight.shape", "[6,416]", "[6,416,1]"},
        {"empty dimension", "tensors.golden.rows_t2_d416.weight.shape", "[6,416]", "[0,416]"},
        {"packedrow width", "tensors.golden.rows_t2_d416.weight.shape", "[6,416]", "[6,415]"},
    };
    header_refusals(rows, path, packedrow_cases);

    const HeaderRefusal matrix_cases[] = {
        {"matrix tile shape", "tensors.lm_head.weight.shape", R"("shape":[64,256],"sign_in":"HEAD.in.lm_head")",
                              R"("shape":[64,255],"sign_in":"HEAD.in.lm_head")"},
        {"rot_in power of two", "tensors.lm_head.weight.rot_in", R"("rot_in":256,"rot_out":1)",
                                R"("rot_in":3,"rot_out":1)"},
        {"rot_out divisor", "tensors.lm_head.weight.rot_out", R"("rot_in":256,"rot_out":1)",
                            R"("rot_in":256,"rot_out":128)"},
        {"sign block", "tensors.HEAD.in.lm_head.block", R"("block":256,"kind":"signs")", R"("block":3,"kind":"signs")"},
        {"sign n", "tensors.HEAD.in.lm_head.n", R"("n":256,"parts":{"bits":[0,32]})", R"("n":255,"parts":{"bits":[0,32]})"},
        {"missing sign name", "tensors.lm_head.weight.sign_in: does not name a signs record",
                              R"("sign_in":"HEAD.in.lm_head")", R"("sign_in":"missing")"},
        {"non-sign reference", "tensors.lm_head.weight.sign_in: does not name a signs record",
                               R"("sign_in":"HEAD.in.lm_head")", R"("sign_in":"golden.embedding_int8.weight")"},
        {"null with rotation", "tensors.lm_head.weight.sign_in",
                               R"("sign_in":"HEAD.in.lm_head")", R"("sign_in":null)"},
        {"sign with identity", "tensors.lm_head.weight.sign_in", R"("rot_in":256,"rot_out":1)",
                               R"("rot_in":1,"rot_out":1)"},
        {"sign block mismatch", "tensors.lm_head.weight.sign_in: HEAD.in.lm_head: n or block",
                                R"("rot_in":256,"rot_out":1)", R"("rot_in":128,"rot_out":1)"},
        {"sign width mismatch", "tensors.lm_head.weight.sign_in: MTP.in.layers.0.mlp.experts.gate_up: n or block",
                                R"("rot_in":256,"rot_out":1,"shape":[64,256],"sign_in":"HEAD.in.lm_head")",
                                R"("rot_in":128,"rot_out":1,"shape":[64,256],"sign_in":"MTP.in.layers.0.mlp.experts.gate_up")"},
    };
    header_refusals(ends, path, matrix_cases);

    const Fixture part_control = single_tensor(
        R"({"kind":"int8row","layer":-1,"parts":{"scale":[0,2],"u8":[64,32]},"role":"table","shape":[1,32]})",
        std::string(1, '\1') + std::string(95, '\0'));
    part_control.save(path);
    check(File(path, {.verify_payload = true}).record("test").part("scale").size() == 2, "part positive control");
    const HeaderRefusal part_cases[] = {
        {"part missing", "tensors.test.parts.u8", R"(,"u8":[64,32])", ""},
        {"part size", "tensors.test.parts.u8", R"("u8":[64,32])", R"("u8":[64,31])"},
    };
    for (const auto & test : part_cases) {
        // Keep the entire layout legal so these isolate the kind's part requirements.
        auto f = part_control;
        f.replace(test.from, test.to);
        f.payload.resize(test.to.empty() ? 2 : 95);
        f.rehash_tensor("test");
        f.save(path);
        refuses(test.field, [&] { File bad(path); });
    }
}

void part_diagnostics(const fs::path & vectors) {
    const TempFolder tmp;
    const Fixture ends(vectors / "ends.fitq");
    const HeaderRefusal cases[] = {
        {"part shortened across alignment", "tensors.lm_head.weight.parts.s_row: missing or wrong nbytes",
                                            R"("s_row":[5504,128])", R"("s_row":[5504,64])"},
        {"part removed before next offset", "tensors.lm_head.weight.parts.s_row: missing or wrong nbytes",
                                            R"("s_row":[5504,128],)", ""},
    };
    header_refusals(ends, tmp.path / "layout.fitq", cases);
}

void metadata_refusals(const fs::path & vectors) {
    const TempFolder tmp;
    const Fixture rows(vectors / "rows.fitq");
    const std::string tensor_prefix = R"("golden.rows_t2_d416.weight":")";
    const std::string tensor_digit = tensor_prefix + rows.text[rows.after(tensor_prefix)];
    const std::string weights = rows.text.substr(rows.after(R"("weights_sha256":")"), 64);
    const std::string short_weights = weights.substr(1);
    const HeaderRefusal cases[] = {
        {"names missing", "meta.names", R"("names":)", R"("names_removed":)"},
        {"names type", "meta.names: wrong JSON type", R"("names":{"embedding":"model.language_model.embed_tokens.weight","experts":"mlp.experts","head":"lm_head.weight","layers":"model.language_model.layers."})",
                       R"("names":null)"},
        {"names count", "meta.names: expected exactly", R"("head":"lm_head.weight",)", ""},
        {"names key", "meta.names.head: missing", R"("head":"lm_head.weight")", R"("hd":"lm_head.weight")"},
        {"names empty", "meta.names.head: expected a non-empty string", R"("head":"lm_head.weight")", R"("head":"")"},
        {"names value type", "meta.names.head: expected a non-empty string", R"("head":"lm_head.weight")", R"("head":1)"},
        {"sizes", "meta.sizes", R"("snapshot":"1.0")", R"("sizes":{},"snapshot":"1.0")"},
        {"stats", "meta.stats", R"("snapshot":"1.0")", R"("snapshot":"1.0","stats":{})"},
        {"signature hex", "meta.signature: expected 64 lowercase hex digits", R"("signature":")",
                          R"("signature":"A)", Seal::none},
        {"short weights digest", "meta.weights_sha256: expected 64 lowercase hex digits", weights,
                                 short_weights, Seal::header},
        {"tensor hex", "meta.tensor_sha256.golden.rows_t2_d416.weight: expected 64 lowercase hex digits",
                       tensor_digit, R"("golden.rows_t2_d416.weight":"G)"},
    };
    header_refusals(rows, tmp.path / "meta.fitq", cases);
}

void value_refusals(const fs::path & vectors) {
    const TempFolder tmp;
    const auto path = tmp.path / "values.fitq";
    const Fixture rows(vectors / "rows.fitq"), ends(vectors / "ends.fitq");
    const auto signs = single_tensor(R"({"block":1,"kind":"signs","layer":-1,"n":3,"parts":{"bits":[0,4]},"role":"signs","shape":[3]})",
                                     std::string(4, '\0'));
    const auto boolean = single_tensor(R"({"dtype":"BOOL","kind":"exact","layer":-1,"parts":{"data":[0,2]},"role":"test","shape":[2]})",
                                       std::string("\0\1", 2));
    struct ValueRefusal {
        const Fixture & control;
        std::string name, part;
        std::string_view bytes;
    };
    const ValueRefusal cases[] = {
        {rows, "golden.rows_t2_d416.weight", "scale", std::string_view("\0\0", 2)},
        {ends, "lm_head.weight", "s_row", std::string_view("\0\x7c", 2)},
        {ends, "lm_head.weight", "s_row", std::string_view("\0\0", 2)},
        {signs, "test", "bits", "\x08"},
        {boolean, "test", "data", "\x02"},
    };
    for (const auto & test : cases) {
        auto f = test.control;
        f.save(path);
        check(!File(path, {.verify_payload = true}).record(test.name).part(test.part).empty(), "payload positive control");
        f.payload.replace(f.part_offset(test.name, test.part), test.bytes.size(), test.bytes);
        f.rehash_tensor(test.name); // The malformed value, not its digest, must trigger the refusal.
        f.save(path);
        refuses("tensors." + test.name + ".parts." + test.part + ":", [&] { File bad(path, {.verify_payload = true}); });
        if (test.part == "s_row") {
            const File cheap(path);
            refuses("tensors." + test.name + ".parts.s_row:",
                    [&] { (void) tqllm::fitq::pack_matrix_payload(cheap, cheap.record(test.name)); });
        }
    }

    // Cheap-open pack_matrix_payload must also reject non-zero unused sign bits in sign_in and out_signs.
    const std::string zero(64, '0');
    const auto make_mat_signs_fixture = [&](std::string in_bits, std::string out_bits) {
        // Canonical order (m before s, 64B aligned): m.out_signs [0,4], m.s_row [64,32], m.u8 [128,256], s.bits [384,4].
        std::string payload(388, '\0');
        payload.replace(0, 4, out_bits);
        for (size_t r = 0; r < 16; ++r) {
            payload[64 + 2 * r] = '\0';
            payload[64 + 2 * r + 1] = '\x3c'; // FP16 1.0
        }
        payload.replace(384, 4, in_bits);
        Fixture f(R"({"format":"FITQ","meta":{"names":{"embedding":"emb","experts":"exp","head":"out","layers":"l."},)"
                  R"("signature":")" + zero + R"(","snapshot":"1.0","tensor_sha256":{"m":")" + zero +
                  R"(","s":")" + zero + R"("},"weights_sha256":")" + zero + R"("},"tensors":{"m":{)"
                  R"("kind":"plain8","layer":0,"parts":{"out_signs":[0,4],"s_row":[64,32],"u8":[128,256]},)"
                  R"("role":"linear","rot_in":16,"rot_out":16,"shape":[16,16],"sign_in":"s"},"s":{)"
                  R"("block":16,"kind":"signs","layer":0,"n":16,"parts":{"bits":[384,4]},"role":"signs","shape":[16]}})"
                  R"(,"version":1})", std::move(payload));
        f.rehash_tensor("s");
        f.rehash_tensor("m");
        return f;
    };
    const auto good_mat = make_mat_signs_fixture(std::string(4, '\0'), std::string(4, '\0'));
    good_mat.save(path);
    {
        const File ok(path);
        check(!tqllm::fitq::pack_matrix_payload(ok, ok.record("m")).empty(), "valid 16x16 sign matrix control");
    }
    const auto bad_in = make_mat_signs_fixture(std::string("\0\0\x01\0", 4), std::string(4, '\0'));
    bad_in.save(path);
    {
        const File cheap(path);
        refuses("tensors.s.parts.bits:", [&] { (void) tqllm::fitq::pack_matrix_payload(cheap, cheap.record("m")); });
    }
    const auto bad_out = make_mat_signs_fixture(std::string(4, '\0'), std::string("\0\0\x01\0", 4));
    bad_out.save(path);
    {
        const File cheap(path);
        refuses("tensors.m.parts.out_signs:", [&] { (void) tqllm::fitq::pack_matrix_payload(cheap, cheap.record("m")); });
    }
}

void metadata_and_locations(const fs::path & vectors) {
    const auto ends_path = vectors / "ends.fitq";
    const Fixture source(ends_path);
    const File ends(ends_path);
    constexpr std::string_view config_hash = "8d9986e9ced20f68cc70dbf04689c935c454947141eec76685b33c9f668ce7d8";
    check(ends.meta_json("snapshot") == R"("1.0")", "snapshot bytes");
    check(ends.meta_json("partial") == "null", "explicit null partial");
    check(ends.meta_json("model") ==
          (R"({"config_sha256":")" + std::string(config_hash) + R"(","model_type":"golden"})"), "source model JSON");
    check(!ends.meta_json("drafter") && !ends.drafter_target(), "non-drafter has no target");

    const auto drafter_path = vectors / "drafter.fitq";
    const File drafter(drafter_path);
    check(drafter.meta_json("drafter").value().starts_with(R"({"linear":"plain8",)"), "raw drafter JSON");
    const auto target = drafter.drafter_target();
    check(target && target->model_type == "golden" && target->config_sha256 == config_hash && !target->weights_sha256,
          "generic drafter target");

    const TempFolder tmp;
    const auto path = tmp.path / "drafter.fitq";
    Fixture pinned(drafter_path);
    pinned.replace(R"("model_type":"golden"}},"names":)",
                   R"("model_type":"golden","weights_sha256":")" + ends.weights_sha256() + R"("}},"names":)");
    pinned.resign();
    pinned.save(path);
    check(File(tmp.path).drafter_target().value().weights_sha256 == ends.weights_sha256(), "pinned drafter target");

    pinned.replace(R"("model_type":"golden","weights_sha256":)", R"("model_type":"","weights_sha256":)");
    pinned.resign();
    pinned.save(path);
    const File malformed(path);
    check(malformed.meta_json("drafter").has_value(), "opaque drafter metadata allowed on open");
    refuses("meta.drafter.target.model_type", [&] { malformed.drafter_target(); });

    const auto & record = ends.record("lm_head.weight");
    const auto & storage = record.parts.at("streams");
    const auto view = record.part("streams");
    check(storage.path() == ends.path() && storage.size() == view.size() && storage.view().data() == view.data(),
          "part view and location share a mapping");
    const auto expected = ends.size() - source.payload.size() + source.part_offset(record.name, "streams");
    check(storage.offset() == expected, "part location uses absolute file offsets");
    std::ifstream in(storage.path(), std::ios::binary);
    in.seekg(storage.offset());
    std::string position_read(storage.size(), '\0');
    check(bool(in.read(position_read.data(), position_read.size())) &&
          position_read == std::string_view(reinterpret_cast<const char *>(view.data()), view.size()),
          "positioned read equals mapped part");
}

// FORMAT.md section 6.8: tile words come from the same xorshift32 sequence.
std::vector<uint8_t> stream_words(size_t count) {
    std::vector<uint8_t> bytes;
    uint32_t word = 0x12345678;
    for (size_t i = 0; i < count; ++i) {
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
        for (int j = 0; j < 4; ++j) bytes.push_back(uint8_t(word >> (8 * j)));
    }
    return bytes;
}

void check_ring(std::string_view code, tqllm::fitq::Bytes stream, size_t count,
                std::span<const uint8_t> prefix, uint32_t sum, uint32_t checksum) {
    std::vector<uint8_t> q(count);
    tqllm::fitq::decode_ring(code, stream, q);
    check(std::equal(prefix.begin(), prefix.end(), q.begin()), std::string(code) + " ring prefix");
    uint32_t got_sum = 0, got_checksum = 0;
    for (size_t i = 0; i < count; ++i) {
        got_sum += q[i];
        got_checksum += uint32_t(i + 1) * q[i];
    }
    check(got_sum == sum && got_checksum == checksum, std::string(code) + " ring checksum");
}

void codec_t2() {
    constexpr uint8_t prefix[] = {18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66};
    check_ring("t2", stream_words(16), 256, prefix, 32953, 0x0043d88e);
}

void all_codes() {
    struct Vector {
        std::string_view code;
        size_t words;
        uint32_t sum, checksum;
        std::array<uint8_t, 8> prefix;
    };
    constexpr Vector vectors[] = {
        {"t2p5", 20, 31815, 0x003f11f1, {148, 86, 115, 106, 90, 81, 219, 165}},
        {"t3",   24, 33981, 0x0040ff36, {246, 172, 230, 149, 124, 140, 148, 104}},
        {"t3p5", 28,  5395, 0x000a6906, {6, 14, 24, 21, 13, 13, 39, 31}},
        {"t4",   32,  7444, 0x000e8e63, {32, 31, 20, 36, 16, 31, 45, 43}},
        {"t5",   40, 29464, 0x00395cea, {110, 134, 108, 163, 78, 108, 139, 131}},
        {"t6",   48, 29236, 0x0038d490, {102, 110, 116, 167, 91, 120, 156, 160}},
    };
    for (const auto & v : vectors) {
        check_ring(v.code, stream_words(v.words), 256, v.prefix, v.sum, v.checksum);
        check_ring(v.code, std::vector<uint8_t>(4 * v.words), 256, {}, 0, 0);
    }
    check_ring("t2", std::vector<uint8_t>(64), 256, {}, 0, 0);
}

void short_rings() {
    struct Vector {
        std::string_view code;
        size_t count, words;
        uint32_t sum, checksum;
        std::array<uint8_t, 4> prefix;
        int pad_word = -1;
    };
    // The t2p5 and t3 160-value examples use their own streams; the other
    // short rings take the prefix of xorshift32 with their coarse pads cleared.
    constexpr uint32_t t2p5_160[] = {
        0xf41bff65, 0xf514495e, 0xfbc95f61, 0xd487f913, 0x5f1414e1, 0x6c831e85,
        0xe5249cac, 0xa095d974, 0x6cd1c189, 0xc8f9b4d9, 0x323f96e8, 0xdcbc25b9, 0x596e0000,
    };
    constexpr uint32_t t3_160[] = {
        0xecdb3505, 0xc501d738, 0x0333b1ab, 0xd5db8e28, 0x27c558c7, 0x17622b89, 0x10777280,
        0x3ac6bff3, 0x4a2d848f, 0xad3f23f1, 0x6165cd71, 0xc1bba394, 0x0ce65770, 0x070ebaf4, 0xda5a095c,
    };
    constexpr Vector vectors[] = {
        {"t2p5", 160, 13, 20388, 0x00199276, {48, 91, 215, 128}, 12},
        {"t2p5",  32,  3,  3584, 0x0000de96, {148, 166, 115, 121}, 2},
        {"t3",   160, 15, 20040, 0x0018bccd, {62, 137, 138, 56}},
        {"t3",    32,  3,  4353, 0x00011cc9, {246, 124, 135, 107}},
        {"t3p5", 160, 18,  3394, 0x00042672, {18, 27, 15, 23}, 7},
        {"t3p5",  32,  4,   633, 0x00002c29, {10, 14, 5, 20}, 1},
        {"t4",   160, 20,  4656, 0x0005b47d, {24, 19, 34, 17}},
        {"t4",    32,  4,   879, 0x000039f6, {24, 12, 13, 37}},
        {"t5",   160, 25, 18894, 0x00173b1b, {96, 95, 137, 59}},
        {"t5",    32,  5,  3459, 0x0000dcd3, {124, 76, 52, 148}},
        {"t6",   160, 30, 18658, 0x0016f249, {120, 99, 133, 79}},
        {"t6",    32,  6,  3540, 0x0000e2cd, {108, 60, 52, 172}},
    };
    for (const auto & v : vectors) {
        auto stream = stream_words(v.words);
        const uint32_t * words = nullptr;
        if (v.count == 160 && v.code == "t2p5") words = t2p5_160;
        if (v.count == 160 && v.code == "t3") words = t3_160;
        if (words) {
            for (size_t i = 0; i < v.words; ++i) {
                for (unsigned j = 0; j < 4; ++j) stream[4 * i + j] = uint8_t(words[i] >> (8 * j));
            }
        }
        if (v.pad_word >= 0) stream[4 * v.pad_word] = stream[4 * v.pad_word + 1] = 0;
        check_ring(v.code, stream, v.count, v.prefix, v.sum, v.checksum);
        if (v.pad_word >= 0) {
            stream[4 * v.pad_word] = 1;
            refuses("pad bits", [&] { check_ring(v.code, stream, v.count, v.prefix, v.sum, v.checksum); });
        }
    }
}

void rotations(const fs::path & vectors) {
    using namespace tqllm::fitq;
    constexpr std::array<uint8_t, 4> bits{0x56, 0, 0, 0};
    std::array<uint8_t, 8> signs{};
    unpack_signs(bits, signs);
    check(signs == std::array<uint8_t, 8>{0, 1, 1, 0, 1, 0, 1, 0}, "little-endian sign bits");
    auto invalid_bits = bits;
    invalid_bits[3] = 0x80;
    refuses("signs", [&] { unpack_signs(invalid_bits, signs); });

    constexpr std::array<double, 8> input{1, 2, 3, 4, 5, 6, 7, 8};
    auto values = input;
    rotate(values, 4, signs, Rotation::forward);
    check(values == std::array<double, 8>{0, -2, -1, 5, 1, -13, 0, 2}, "signed Sylvester Hadamard");
    rotate(values, 4, signs, Rotation::inverse);
    check(values == input, "inverse uses signs after Hadamard");

    const File file(vectors / "ends.fitq");
    const auto & record = file.record("mtp.fc.weight");
    std::vector<float> rows(record.shape[0] * record.shape[1]);
    rows.front() = 128.0f; // 128 / sqrt(256) / sqrt(64) = 1, before the two signs.
    reconstruct_original(file, record.name, 0, rows);
    std::vector<uint8_t> in(record.shape[1]), out(record.shape[0]);
    unpack_signs(file.record(*record.sign_in).part("bits"), in);
    unpack_signs(record.part("out_signs"), out);
    for (size_t r = 0; r < out.size(); ++r) {
        for (size_t c = 0; c < in.size(); ++c) {
            check(rows[r * in.size() + c] == (in[c] == out[r] ? 1.0f : -1.0f), "two-sided reconstruction");
        }
    }
    refuses("rot_out", [&] { reconstruct_original(file, record.name, 1, std::span<float>(rows).first(in.size())); });
}

std::vector<uint8_t> as_f32_le(std::span<const float> values) {
    std::vector<uint8_t> bytes;
    bytes.reserve(4 * values.size());
    for (float value : values) {
        const auto bits = std::bit_cast<uint32_t>(value);
        for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(bits >> (8 * i)));
    }
    return bytes;
}

std::vector<uint8_t> base64(std::string_view text) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> bytes;
    unsigned buffer = 0, bits = 0;
    for (char c : text) {
        if (c == '=') break;
        const auto digit = alphabet.find(c);
        check(digit != std::string_view::npos, "invalid golden base64 digit");
        buffer = (buffer << 6) | unsigned(digit);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(uint8_t(buffer >> bits));
        }
    }
    return bytes;
}

float read_f32_le(const uint8_t * bytes) {
    const uint32_t bits = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
        uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
    return std::bit_cast<float>(bits);
}

const tqllm::Json & key(const tqllm::Json & object, const std::string & name) {
    const auto * entry = object.get(name);
    check(entry != nullptr, "missing golden key " + name);
    return *entry;
}

void first_values(const tqllm::Json & expected, std::span<const float> got, const std::string & name) {
    check(expected.arr.size() <= got.size(), name + ": golden prefix longer than data");
    for (size_t i = 0; i < expected.arr.size(); ++i) {
        check(std::bit_cast<uint32_t>(float(expected.arr[i].num)) == std::bit_cast<uint32_t>(got[i]),
              name + ": fp32 prefix differs at " + std::to_string(i));
    }
}

size_t original_against_golden(const File & file, const tqllm::fitq::Record & record,
                               const tqllm::Json & expected, std::span<float> values) {
    using namespace tqllm::fitq;
    const size_t width = record.shape[1], block = record.rot_out;
    for (size_t r = 0; r < record.shape[0]; r += block) {
        reconstruct_original(file, record.name, r, values.subspan(r * width, block * width));
    }
    const auto reference = base64(key(expected, "orig_f32_b64").str);
    const auto digest = key(expected, "orig_f32_sha256").str;
    check(reference.size() == values.size() * 4 && sha256(reference) == digest, record.name + ": invalid original golden");
    const auto bytes = as_f32_le(values);
    if (bytes == reference) {
        first_values(key(expected, "first16_orig"), values, record.name);
        return 0;
    }
    // Section 7.4 permits different fp64 summation orders in original-basis reconstruction.
    for (size_t base = 0; base < values.size(); base += width) {
        double error = 0, peak = 0;
        for (size_t c = 0; c < width; ++c) {
            const double ref = read_f32_le(reference.data() + 4 * (base + c));
            const double got = values[base + c];
            check(std::isfinite(got) && std::isfinite(ref), record.name + ": non-finite original value");
            error = std::max(error, std::abs(got - ref));
            peak = std::max(peak, std::abs(ref));
        }
        check(error <= 0x1p-22 * peak, record.name + ": original-basis row exceeds section 7.4 tolerance");
    }
    return 1;
}

void golden(const fs::path & vectors) {
    using namespace tqllm::fitq;
    const auto expected = tqllm::parse_json(read(vectors / "EXPECTED.json"));
    check(key(expected, "format").str == "fitq-golden/1", "golden format");
    size_t tensors = 0, original_rounding = 0;
    for (const auto & [filename, entry] : key(expected, "files").obj) {
        const File file(vectors / filename, {.verify_payload = true});
        check(file.size() == size_t(key(entry, "bytes").num), filename + ": file size");
        check(sha256(read(file.path())) == key(entry, "file_sha256").str, filename + ": file hash");
        const auto & records = key(entry, "tensors").obj;
        check(records.size() == file.records().size(), filename + ": golden record count");
        for (const auto & [name, exp] : records) {
            ++tensors;
            const auto & rec = file.record(name);
            check(rec.kind == key(exp, "kind").str, name + ": kind");
            if (rec.kind == "signs") {
                std::vector<uint8_t> negative(rec.shape[0]);
                unpack_signs(rec.part("bits"), negative);
                check(negative.size() == size_t(key(exp, "n").num) && rec.block == size_t(key(exp, "block").num),
                      name + ": signs dimensions");
                check(sha256(negative) == key(exp, "neg_sha256").str, name + ": sign bits");
                const auto & first = key(exp, "first16_neg").arr;
                check(first.size() <= negative.size(), name + ": signs prefix size");
                for (size_t i = 0; i < first.size(); ++i) check(negative[i] == first[i].num, name + ": signs prefix");
                continue;
            }
            const auto & dims = key(exp, "shape").arr;
            check(dims.size() == rec.shape.size(), name + ": rank");
            for (size_t i = 0; i < dims.size(); ++i) check(rec.shape[i] == size_t(dims[i].num), name + ": dimension");
            if (rec.kind == "exact") {
                check(rec.dtype == key(exp, "dtype").str, name + ": exact dtype");
                check(sha256(rec.part("data")) == key(exp, "raw_sha256").str, name + ": exact bytes");
                continue;
            }
            const size_t rows = rec.shape[0], width = rec.shape[1];
            std::vector<float> values(rows * width);
            for (size_t r = 0; r < rows; ++r) decode_row(rec, r, std::span(values).subspan(r * width, width));
            const auto digest = sha256(as_f32_le(values));
            if (rec.kind == "int8row" || rec.kind == "packedrow") {
                check(rec.code == key(exp, "code").str, name + ": table code");
                check(digest == key(exp, "values_f32_sha256").str, name + ": table values");
                first_values(key(exp, "first16"), values, name);
            } else {
                check(digest == key(exp, "rotated_f32_sha256").str, name + ": rotated values");
                first_values(key(exp, "first16_rotated"), values, name);
                original_rounding += original_against_golden(file, rec, exp, values);
            }
        }
    }
    check(tensors == 30, "expected 30 golden records");
    std::cout << tensors << " golden records; " << original_rounding << " original-basis tensors used section 7.4 tolerance\n";
}

void packedrow_refusals(const fs::path & vectors) {
    using namespace tqllm::fitq;
    const auto path = vectors / "rows.fitq";
    const TempFolder tmp;
    const auto out = tmp.path / "pad.fitq";
    for (const auto & [name, pad_byte] : {
             std::pair{"golden.rows_t2p5_d32.weight", 2 * 4},
             {"golden.rows_t3p5_d416.weight", (28 + 7) * 4},
         }) {
        Fixture f(path);
        f.payload[f.part_offset(name, "streams") + pad_byte] |= 1;
        f.rehash_tensor(name);
        f.save(out);
        refuses("non-zero packedrow tail pad bits", [&] { File bad(out, {.verify_payload = true}); });
        const File lazy(out);
        const auto & rec = lazy.record(name);
        std::vector<float> row(rec.shape[1]);
        refuses("pad bits", [&] { decode_row(rec, 0, row); });
        decode_row(rec, 1, row);
    }
}

void packed_payload_roundtrip(const fs::path & vectors) {
    using namespace tqllm::fitq;
    for (const char * fname : {"ends.fitq", "drafter.fitq"}) {
        const File file(vectors / fname, {.verify_payload = true});
        for (const auto & [name, rec] : file.records()) {
            if (rec.kind != "packed" && rec.kind != "plain8") continue;
            const auto payload = pack_matrix_payload(file, rec);
            const size_t rows = rec.shape[0], cols = rec.shape[1];
            std::vector<float> expected(rows * cols), got(rows * cols);
            for (size_t r = 0; r < rows; ++r) decode_row(rec, r, std::span(expected).subspan(r * cols, cols));
            for (size_t r = 0; r < rows; r += rec.rot_out)
                reconstruct_original(file, name, r, std::span(expected).subspan(r * cols, rec.rot_out * cols));
            const uint8_t code = uint8_t(payload[4]);
            decode_mat_original(code, payload, int64_t(rows), int64_t(cols), got.data());
            check(got == expected, name + ": decode_mat_original differs from reconstruct_original");
            refuses("header size", [&] {
                decode_mat_original(code, std::span<const char>(payload).first(sizeof(tqllm::FitqMat) - 1),
                                    int64_t(rows), int64_t(cols), got.data());
            });
            refuses("payload size", [&] {
                decode_mat_original(code, std::span<const char>(payload).first(payload.size() - 1),
                                    int64_t(rows), int64_t(cols), got.data());
            });
            {
                auto oversized = payload;
                oversized.push_back('\0');
                refuses("payload size", [&] {
                    decode_mat_original(code, oversized, int64_t(rows), int64_t(cols), got.data());
                });
            }
            if (rec.kind == "plain8" && rec.rot_out == 1 && rows >= 4) {
                const std::array<uint32_t, 3> ids{uint32_t(rows - 1), 0u, 2u};
                const auto sub = slice_plain8_rows(payload, ids);
                std::vector<float> sub_got(ids.size() * cols);
                decode_mat_original(tqllm::kFitqCodePlain8, sub, int64_t(ids.size()), int64_t(cols), sub_got.data());
                for (size_t i = 0; i < ids.size(); ++i) {
                    const auto exp_row = std::span(expected).subspan(size_t(ids[i]) * cols, cols);
                    const auto got_row = std::span(sub_got).subspan(i * cols, cols);
                    check(std::equal(got_row.begin(), got_row.end(), exp_row.begin()), name + ": slice_plain8_rows differs");
                }
            }
        }
    }

    // rot_in = 8192 (rot_in_log2 = 13) matches the A8 kernel width cap cols <= 8192; rot_in_log2 = 14 is refused.
    {
        constexpr size_t rows = 16, cols = 8192;
        tqllm::FitqMat hdr{};
        hdr.code = tqllm::kFitqCodePlain8;
        hdr.rot_in_log2 = 13;
        hdr.flags = 2;
        hdr.rows = uint32_t(rows);
        hdr.cols = uint32_t(cols);
        hdr.sign_bytes = uint32_t(cols / 8);
        hdr.row_scale_bytes = uint32_t(rows * 2);
        hdr.stream_bytes = uint32_t(rows * cols);
        std::vector<char> raw(sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.stream_bytes, 0);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        uint32_t seed = 0x13579bdfu;
        for (size_t i = 0; i < hdr.sign_bytes; ++i) {
            seed = seed * 1664525u + 1013904223u;
            raw[sizeof hdr + i] = char(seed >> 24);
        }
        std::vector<uint8_t> in_signs(cols);
        unpack_signs({reinterpret_cast<const uint8_t *>(raw.data() + sizeof hdr), hdr.sign_bytes}, in_signs);
        const uint16_t one_f16 = 0x3c00u;
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(raw.data() + sizeof hdr + hdr.sign_bytes + 2 * r, &one_f16, sizeof one_f16);
        const size_t stream_off = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes;
        std::vector<float> expected(rows * cols), got(rows * cols);
        std::vector<double> row_d(cols);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                seed = seed * 1664525u + 1013904223u;
                const uint8_t q = uint8_t(seed >> 24);
                raw[stream_off + r * cols + c] = char(q);
                row_d[c] = double(float(q) - 128.0f);
            }
            rotate(row_d, cols, in_signs, Rotation::inverse);
            for (size_t c = 0; c < cols; ++c) expected[r * cols + c] = float(row_d[c]);
        }
        decode_mat_original(tqllm::kFitqCodePlain8, raw, int64_t(rows), int64_t(cols), got.data());
        check(got == expected, "decode_mat_original rot_in=8192 differs from reference");
        hdr.rot_in_log2 = 14;
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        refuses("header", [&] {
            decode_mat_original(tqllm::kFitqCodePlain8, raw, int64_t(rows), int64_t(cols), got.data());
        });
    }

    // Physical GGUF files must refuse internal FITQ type IDs before any host dequant read.
    const TempFolder tmp;
    const auto gguf_path = tmp.path / "fitq_internal.gguf";
    std::vector<char> gguf = {'G', 'G', 'U', 'F'};
    auto put = [&](auto v) {
        const auto * p = reinterpret_cast<const char *>(&v);
        gguf.insert(gguf.end(), p, p + sizeof(v));
    };
    put(uint32_t(3));
    put(uint64_t(1));
    put(uint64_t(0));
    const std::string tname = "w";
    put(uint64_t(tname.size()));
    gguf.insert(gguf.end(), tname.begin(), tname.end());
    put(uint32_t(2));
    put(uint64_t(16));
    put(uint64_t(16));
    put(uint32_t(tqllm::GGML_FITQ_T4));
    put(uint64_t(0));
    gguf.resize((gguf.size() + 31) / 32 * 32 + 256, '\0');
    write(gguf_path, std::string_view(gguf.data(), gguf.size()));
    refuses("internal FITQ type", [&] { (void) tqllm::gguf_open_shard(gguf_path.string()); });
}

} // namespace

int main(int argc, char ** argv) {
    try {
        check(argc == 2, "usage: test-fitq-format VECTORS");
        container(argv[1]);
        unreadable_folder(argv[1]);
        record_refusals(argv[1]);
        part_diagnostics(argv[1]);
        metadata_refusals(argv[1]);
        value_refusals(argv[1]);
        metadata_and_locations(argv[1]);
        codec_t2();
        all_codes();
        short_rings();
        rotations(argv[1]);
        packedrow_refusals(argv[1]);
        golden(argv[1]);
        packed_payload_roundtrip(argv[1]);
        std::cout << "FITQ format checks passed\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
