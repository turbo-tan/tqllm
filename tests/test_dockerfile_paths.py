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
        if line.upper().startswith("FROM "):
            stages.append([line])
        elif stages:
            stages[-1].append(line)
    return stages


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

        build_text = "\n".join(stages[0])
        runtime_text = "\n".join(runtime_stage)
        all_text = "\n".join(instructions)

        self.assertIn("NVIDIA_VISIBLE_DEVICES=all", runtime_text)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute,utility", runtime_text)
        self.assertIn('NVIDIA_REQUIRE_CUDA="cuda>=13.0"', runtime_text)
        self.assertRegex(runtime_text, r"\bldconfig\b")
        self.assertIn("COPY --from=build /out/lib/ /usr/lib/", runtime_stage)
        self.assertIn(
            "COPY --from=build /out/licenses/ /usr/local/share/tqllm/licenses/nvidia/",
            runtime_stage,
        )
        self.assertIn(r"libcuda\.so\.1 => not found", runtime_text)
        self.assertIn("copy_so()", build_text)
        self.assertIn('cp -aL "$lic"', build_text)
        self.assertIn("cp -aL /usr/share/doc/libnccl2/copyright", build_text)
        self.assertIn("EULA.txt", build_text)
        self.assertIn("libnccl2/copyright", build_text)
        self.assertIn("x86_64-linux-gnu", build_text)
        self.assertIn("aarch64-linux-gnu", build_text)

        for lib in REQUIRED_CUDA_LIBS:
            self.assertIn(lib, build_text, f"required runtime library missing from build staging: {lib}")

        bad = sorted(set(EXCLUDED_CUDA_LIB_RE.findall(all_text)))
        self.assertEqual(bad, [], f"excluded CUDA libraries referenced in Dockerfile: {bad}")


if __name__ == "__main__":
    unittest.main()
