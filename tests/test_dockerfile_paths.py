"""Every path the Dockerfile copies from the build context exists, and the runtime stage ships only the CUDA libs needed."""
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

REQUIRED_CUDA_LIBS = (
    "libcudart.so.13",
    "libcublas.so.13",
    "libcublasLt.so.13",
    "libcusolver.so.12",
    "libcusparse.so.12",
    "libnvJitLink.so.13",
    "libnccl.so.2",
)
EXCLUDED_CUDA_LIB_RE = re.compile(
    r"\b(?:libcufft|libcufftw|libnpp\w*|libcurand|libnvrtc\w*|libcusolverMg|libcufile\w*|libnvjpeg|libcupti|libnvfatbin|libnvvm|libnvblas)\b"
)


def _logical_instructions(text):
    """Return non-comment Dockerfile lines with backslash continuations joined."""
    joined = []
    buf = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            joined.append(buf + stripped)
            buf = ""
    if buf:
        joined.append(buf.strip())
    return joined


def _stages(text):
    stages = []
    for line in _logical_instructions(text):
        if re.match(r"^FROM\s+", line, re.IGNORECASE):
            stages.append([line])
        elif stages:
            stages[-1].append(line)
    return stages


def _find_instruction(lines, predicate):
    for idx, line in enumerate(lines):
        if predicate(line):
            return idx, line
    return None, None


class DockerfilePaths(unittest.TestCase):
    def test_copy_sources_exist(self):
        missing = []
        for line in (REPO / "Dockerfile").read_text().splitlines():
            m = re.match(r"\s*COPY\s+(?!--from)(.+)\s+\S+\s*$", line)
            if not m:
                continue
            for src in m.group(1).split():
                if not (REPO / src.rstrip("/")).exists():
                    missing.append(src)
        self.assertEqual(missing, [], "Dockerfile COPY sources missing from the repository")

    def test_runtime_stage_uses_slim_ubuntu_and_required_libs_only(self):
        text = (REPO / "Dockerfile").read_text()
        instructions = _logical_instructions(text)
        stages = _stages(text)
        self.assertGreaterEqual(len(stages), 2, "expected multi-stage Dockerfile")

        build_from = stages[0][0]
        runtime_stage = stages[-1]
        runtime_from = runtime_stage[0]

        m = re.search(r"ubuntu(\d+\.\d+)", build_from)
        self.assertIsNotNone(m, f"expected Ubuntu version in build FROM: {build_from}")
        ubuntu_ver = m.group(1)

        self.assertNotRegex(
            runtime_from,
            r"nvidia/cuda:.*-runtime-",
            f"runtime stage must not use nvidia/cuda runtime base image: {runtime_from}",
        )
        self.assertRegex(
            runtime_from,
            rf"^FROM\s+ubuntu:{re.escape(ubuntu_ver)}(?:\s|$)",
            f"runtime stage should match builder Ubuntu {ubuntu_ver}: {runtime_from}",
        )

        build_stage = stages[0]
        runtime_text = "\n".join(runtime_stage)
        all_text = "\n".join(instructions)

        self.assertIn("NVIDIA_VISIBLE_DEVICES=all", runtime_text)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute,utility", runtime_text)
        self.assertRegex(runtime_text, r"""NVIDIA_REQUIRE_CUDA=["']?cuda>=13\.0["']?""")
        self.assertIn(
            "LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
            runtime_text,
        )

        copy_libs_idx, _ = _find_instruction(
            runtime_stage,
            lambda line: re.match(r"^COPY\s+(?:--\S+\s+)*--from=build\s+/out/lib/\s+/usr/lib/\s*$", line),
        )
        self.assertIsNotNone(copy_libs_idx, "runtime stage must copy /out/lib/ to /usr/lib/")
        copy_lics_idx, _ = _find_instruction(
            runtime_stage,
            lambda line: re.match(
                r"^COPY\s+(?:--\S+\s+)*--from=build\s+/out/licenses/\s+/usr/local/share/tqllm/licenses/nvidia/\s*$",
                line,
            ),
        )
        self.assertIsNotNone(copy_lics_idx, "runtime stage must copy /out/licenses/ to licenses/nvidia/")

        verify_idx, verify_line = _find_instruction(
            runtime_stage,
            lambda line: line.upper().startswith("RUN ") and "ldconfig" in line and "ldd" in line,
        )
        self.assertIsNotNone(verify_idx, "runtime stage must run ldconfig and ldd verification")
        self.assertLess(copy_libs_idx, verify_idx, "/out/lib/ must be copied before runtime ldconfig/ldd check")
        self.assertIn("set -eu", verify_line)
        self.assertLess(verify_line.index("ldconfig"), verify_line.index("ldd"))
        for binary in ("/usr/local/bin/tqserve", "/usr/local/bin/tqtokenize", "/usr/local/bin/tqfn-pack"):
            self.assertIn(binary, verify_line)
        self.assertIn("libcuda", verify_line)
        self.assertIn("not found", verify_line)
        self.assertIn("exit 1", verify_line)

        stage_idx, stage_line = _find_instruction(
            build_stage,
            lambda line: line.upper().startswith("RUN ") and "libcudart.so.13" in line,
        )
        self.assertIsNotNone(stage_idx, "build stage must have a library/license staging RUN instruction")
        copy_src_idx, _ = _find_instruction(
            build_stage,
            lambda line: re.match(r"^COPY\s+src(?:/|\s)", line),
        )
        self.assertIsNotNone(copy_src_idx, "build stage must copy src/")
        self.assertLess(stage_idx, copy_src_idx, "library staging should precede COPY src for layer caching")

        self.assertIn("/usr/local/cuda/EULA.txt", stage_line)
        self.assertIn("/usr/share/doc/cuda-cudart-13-0/copyright", stage_line)
        self.assertIn("/out/licenses/EULA.txt", stage_line)
        self.assertIn("/usr/share/doc/libnccl2/copyright", stage_line)
        self.assertIn("/out/licenses/NCCL-copyright", stage_line)
        self.assertIn("exit 1", stage_line)
        self.assertIn("x86_64-linux-gnu", stage_line)
        self.assertIn("aarch64-linux-gnu", stage_line)

        for lib in REQUIRED_CUDA_LIBS:
            self.assertRegex(
                stage_line,
                rf"(?<![\w.]){re.escape(lib)}(?![\w.])",
                f"required runtime library missing from build staging: {lib}",
            )

        bad = sorted(set(EXCLUDED_CUDA_LIB_RE.findall(all_text)))
        self.assertEqual(bad, [], f"excluded CUDA libraries referenced in Dockerfile: {bad}")


if __name__ == "__main__":
    unittest.main()
