// Model::Model --exact strict enforcement: refuses before constructing the engine when the engine has no exact path,
// a conflicting approximate option is set, or a Flash-Next approximation env var is set (including on a non-.tqfn path).
#include "engine/engine.hpp"
#include "engine/registry.hpp"
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef TQLLM_NEED_BUILTIN_ENGINES_STUB
namespace tqllm {
void register_builtin_engines() {}
}  // namespace tqllm
#endif

namespace {

int g_exact_make_calls = 0;
int g_inexact_make_calls = 0;
int g_flashnext_make_calls = 0;

struct DummyEngine final : tqllm::Engine {
    uint32_t step(uint32_t, uint32_t, bool, float *) override { return 0; }
    uint32_t vocab() const override { return 32; }
    uint32_t eos() const override { return 0; }
    uint32_t context() const override { return 4096; }
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 16; }
    void synchronize() override {}
};

void register_stub_engines() {
    tqllm::register_engine({
        "stub_exact_test",
        [](const std::filesystem::path & p) { return p.filename() == "stub_exact_test.gguf"; },
        [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
            ++g_exact_make_calls;
            return std::make_unique<DummyEngine>();
        },
        /*exact_path=*/true,
        /*shared_context=*/true,
    });
    tqllm::register_engine({
        "stub_inexact_test",
        [](const std::filesystem::path & p) { return p.filename() == "stub_inexact_test.gguf"; },
        [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
            ++g_inexact_make_calls;
            return std::make_unique<DummyEngine>();
        },
        /*exact_path=*/false,
        /*shared_context=*/true,
    });
    tqllm::register_engine({
        "flashnext",
        [](const std::filesystem::path & p) { return p.filename() == "stub_qwen4exp_test.gguf"; },
        [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
            ++g_flashnext_make_calls;
            return std::make_unique<DummyEngine>();
        },
        /*exact_path=*/true,
        /*shared_context=*/true,
        /*native_qsa=*/true,
    });
}

struct EnvGuard {
    const char * key;
    std::string prev;
    bool had = false;
    static void set(const char * k, const char * val) {
#ifdef _WIN32
        _putenv_s(k, val ? val : "");
#else
        if (val) setenv(k, val, 1);
        else unsetenv(k);
#endif
    }
    EnvGuard(const char * k, const char * val) : key(k) {
        if (const char * old = std::getenv(k)) { had = true; prev = old; }
        set(k, val);
    }
    ~EnvGuard() { set(key, had ? prev.c_str() : nullptr); }
};

}  // namespace

int main() {
    register_stub_engines();
    int fail = 0;
    auto expect = [&](bool ok, const char * what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++fail; }
    };

    // 1. Exact engine with --exact strict and no conflicts loads cleanly.
    {
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = true;
        const int before = g_exact_make_calls;
        tqllm::Model m("stub_exact_test.gguf", "", 4096, 1, o);
        expect(g_exact_make_calls == before + 1 && m.fit_note().empty(),
               "exact engine with --exact strict and no conflicts loads cleanly");
    }

    // 2. Engine with exact_path == false: --exact strict throws before calling make().
    {
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = true;
        const int before = g_inexact_make_calls;
        bool threw = false;
        std::string what;
        try {
            tqllm::Model m("stub_inexact_test.gguf", "", 4096, 1, o);
            (void) m;
        } catch (const std::invalid_argument & e) {
            threw = true;
            what = e.what();
        }
        expect(threw && g_inexact_make_calls == before &&
               what.find("--exact strict") != std::string::npos &&
               what.find("no exact path") != std::string::npos,
               "--exact strict refuses engine without exact_path before make()");
    }

    // 3. Engine with exact_path == false: --exact on warns, loads, and records fit_note().
    {
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = false;
        const int before = g_inexact_make_calls;
        tqllm::Model m("stub_inexact_test.gguf", "", 4096, 1, o);
        expect(g_inexact_make_calls == before + 1 &&
               m.fit_note().find("exact on, overridden by:") != std::string::npos,
               "--exact on allows inexact engine with warning and fit_note");
    }

    // 4. Exact engine with conflicting options (--kv q8, --qsa-from, --turn-chunks fast, --draft-history on, --kv-compact):
    //    --exact strict refuses before calling make().
    {
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = true;
        o.kv = "q8";
        o.qsa_from = 16384;
        o.turn_fast = true;
        o.draft_history = 1;
        o.kv_compact = 4;
        const int before = g_exact_make_calls;
        bool threw = false;
        std::string what;
        try {
            tqllm::Model m("stub_exact_test.gguf", "", 4096, 1, o);
            (void) m;
        } catch (const std::invalid_argument & e) {
            threw = true;
            what = e.what();
        }
        expect(threw && g_exact_make_calls == before &&
               what.find("KV q8/q8") != std::string::npos &&
               what.find("--qsa-from 16384") != std::string::npos &&
               what.find("--turn-chunks fast") != std::string::npos &&
               what.find("--draft-history on") != std::string::npos &&
               what.find("--kv-compact 4") != std::string::npos,
               "--exact strict refuses conflicting options before make()");
    }

    // 5. Flash-Next engine matched by engine.name == "flashnext" on a .gguf path detects TQFN_*, TQFN_PREFILL_MXFP8, and TQFN_KV.
    {
        EnvGuard g1("TQFN_CPU_MISS", "4");
        EnvGuard g2("TQFN_KV", "qsa-q8");
        EnvGuard g3("TQFN_PREFILL_MXFP8", "1");
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = true;
        const int before = g_flashnext_make_calls;
        bool threw = false;
        std::string what;
        try {
            tqllm::Model m("stub_qwen4exp_test.gguf", "", 4096, 1, o);
            (void) m;
        } catch (const std::invalid_argument & e) {
            threw = true;
            what = e.what();
        }
        expect(threw && g_flashnext_make_calls == before &&
               what.find("TQFN_CPU_MISS") != std::string::npos &&
               what.find("TQFN_PREFILL_MXFP8") != std::string::npos &&
               what.find("TQFN_KV=qsa-q8") != std::string::npos,
               "--exact strict detects TQFN_*, TQFN_PREFILL_MXFP8, and TQFN_KV on flashnext GGUF models");
    }

    // 6. Native-QSA engine (flashnext) allows --qsa-from N (denser than native threshold) and TQFN_PREFILL_MXFP8=0 under --exact strict.
    {
        EnvGuard g1("TQFN_CPU_MISS", nullptr);
        EnvGuard g2("TQFN_KV", nullptr);
        EnvGuard g3("TQFN_PREFILL_MXFP8", "0");
        tqllm::EngineOptions o;
        o.exact = true;
        o.exact_strict = true;
        o.qsa_from = 16384;
        const int before = g_flashnext_make_calls;
        tqllm::Model m("stub_qwen4exp_test.gguf", "", 4096, 1, o);
        expect(g_flashnext_make_calls == before + 1 && m.fit_note().empty(),
               "native_qsa engine allows --qsa-from N and TQFN_PREFILL_MXFP8=0 under --exact strict");
    }

    std::printf(fail ? "EXACT_STRICT FAIL\n" : "EXACT_STRICT PASS\n");
    return fail ? 1 : 0;
}
