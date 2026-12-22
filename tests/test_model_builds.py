"""Builds for fewer models (-DTQLLM_MODELS=muse): every model CMake can leave out has its switch in the engine list, still answers
with a clear message when it is left out, and brings sources that no other part of the build names unconditionally."""
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CMAKE = (REPO / "CMakeLists.txt").read_text()
ENGINES = (REPO / "src/backends/cuda/builtin_cuda.cpp").read_text()
NAMES = re.search(r"set\(TQLLM_MODEL_NAMES ([^)]*)\)", CMAKE).group(1).split()
FOLDER = {"nemochonk": "mistral/nemochonk", "ds41": "deepseek/ds41", "inkling2": "inkling2", "nanbeige": "nanbeige", "muse": "muse",
          "nemotron": "nemotron", "gemma4": "gemma", "glm": "glm"}
SELF_REGISTERED = {"flashnext"}  # tqserve links its registration (src/models/qwen/qwen4exp/tqserve_flashnext.cpp)


class ModelBuilds(unittest.TestCase):
    def test_engine_list_has_every_switch(self):
        for name in NAMES:
            if name in SELF_REGISTERED:
                continue
            with self.subTest(model=name):
                self.assertIn(f"#if TQLLM_MODEL_{name.upper()}\n", ENGINES)
                self.assertIn(f'left_out("{name}", {{"', ENGINES)

    def test_qwen_is_registered_last(self):
        """Its last entry takes any converted-checkpoint folder, so an engine registered after it would never be asked."""
        body = ENGINES[ENGINES.index("void register_builtin_engines()"):]
        self.assertGreater(body.index("register_qwen35();"), body.rindex("left_out("))

    def test_kernel_files_sit_behind_their_switch(self):
        """A model's .cu files are the slow part of a build: each is listed only inside if(TQLLM_MODEL_<NAME>)."""
        depth, stack, outside = 0, [], []
        for line in CMAKE.splitlines():
            code = line.split("#", 1)[0].strip()
            if re.match(r"(if|foreach|while|function|macro)\s*\(", code):
                stack.append(code)
            elif re.match(r"else(if)?\s*\(", code) and stack:
                stack[-1] += " " + code
            elif re.match(r"end(if|foreach|while|function|macro)\s*\(", code) and stack:
                stack.pop()
            for name, folder in FOLDER.items():
                if re.search(rf"src/models/{folder}/\S*\.cu\b", code) and not any(f"TQLLM_MODEL_{name.upper()}" in s or "BUILD_TESTING" in s for s in stack):
                    outside.append(f"{name}: {code[:120]}")
        self.assertEqual(outside, [], "kernel files built for every TQLLM_MODELS value:\n" + "\n".join(outside))


if __name__ == "__main__":
    unittest.main()
