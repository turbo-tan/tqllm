// tqserve and tqkld pick the tokenizer the same way: --tokenizer, else the GGUF model itself.
#include "tokenizer_path.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char * what) { std::printf("%-56s %s\n", what, ok ? "ok" : "FAIL"); failures += !ok; };
    check(tqllm::tokenizer_for("m.gguf", "t.tqtok") == "t.tqtok", "--tokenizer wins");
    check(tqllm::tokenizer_for("/models/Qwen3.8-27B-TQ_XS.gguf", "") == "/models/Qwen3.8-27B-TQ_XS.gguf", "GGUF without --tokenizer: the GGUF");
    check(tqllm::tokenizer_for("model.safetensors", "").empty(), "non-GGUF without --tokenizer: none");
    check(tqllm::tokenizer_for(".gguf", "").empty(), "bare extension is not a model");
    check(tqllm::tokenizer_for("", "").empty(), "nothing given: none");
    const auto dir = std::filesystem::temp_directory_path() / "tqfn_tokenizer_test";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "model.fitq").put('\0');
    check(tqllm::tokenizer_for((dir / "model.fitq").string(), "") == (dir / "model.fitq").string(),
          ".fitq without --tokenizer: preserves explicit file path");
    std::ofstream(dir / "m.tqfn") << "# manifest\nmtp=mtp.gguf\ngguf=part-00001.gguf\ngguf=/abs/part-00002.gguf\n";
    check(tqllm::tokenizer_for((dir / "m.tqfn").string(), "") == (dir / "part-00001.gguf").string(), ".tqfn without --tokenizer: its first gguf= shard");
    check(!tqllm::model_uses_fitq((dir / "m.tqfn").string()), ".tqfn with GGUF shards only is not FITQ");
    std::ofstream(dir / "fitq_rel.tqfn") << "gguf=model.fitq\ndrafts=0\n";
    std::ofstream(dir / "fitq_dir.tqfn") << "gguf=" << dir.string() << "\ndrafts=0\n";
    std::ofstream(dir / "fitq_mtp.tqfn") << "gguf=part-00001.gguf\nmtp=model.fitq\n";
    check(tqllm::model_uses_fitq((dir / "model.fitq").string()), "direct .fitq file uses FITQ");
    check(tqllm::model_uses_fitq(dir.string()), "FITQ folder uses FITQ");
    check(tqllm::model_uses_fitq((dir / "fitq_rel.tqfn").string()), ".tqfn wrapping relative .fitq uses FITQ");
    check(tqllm::model_uses_fitq((dir / "fitq_dir.tqfn").string()), ".tqfn wrapping absolute FITQ folder uses FITQ");
    check(tqllm::model_uses_fitq((dir / "fitq_mtp.tqfn").string()), ".tqfn wrapping FITQ mtp= uses FITQ");
    check(!tqllm::model_uses_fitq("") && !tqllm::model_uses_fitq("missing.gguf"), "empty/missing paths do not use FITQ");
    std::ofstream(dir / "abs.tqfn") << "gguf=/models/x-00001.gguf\n";
    check(tqllm::tokenizer_for((dir / "abs.tqfn").string(), "") == "/models/x-00001.gguf", ".tqfn absolute gguf= path kept");
    check(tqllm::tokenizer_for((dir / "m.tqfn").string(), "t.gguf") == "t.gguf", ".tqfn with --tokenizer: --tokenizer wins");
    std::filesystem::remove_all(dir);
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::puts("tokenizer_path: ok");
    return 0;
}
