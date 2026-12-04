"""tools/convert/qwen4exp/hf_to_gguf.py against a stub llama.cpp tree: the merge table is cleared by default, kept with
--merged, and the remaining arguments reach convert_hf_to_gguf.py unchanged."""
import subprocess
import sys
import tempfile
from pathlib import Path

WRAPPER = Path(__file__).resolve().parents[1] / "tools" / "convert" / "qwen4exp" / "hf_to_gguf.py"

STUB_MODEL = "class Qwen4ExpTextModel:\n    _SHARED_INPUT_MERGES = (('merged', ('a', 'b'), False),)\n"
STUB_SCRIPT = ("import sys\nfrom conversion.qwen4exp import Qwen4ExpTextModel as M\n"
               "print(len(M._SHARED_INPUT_MERGES), ' '.join(sys.argv[1:]))\n")


def run(root, *args):
    r = subprocess.run([sys.executable, "-I", str(WRAPPER), "--llama-cpp", str(root), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def main():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "conversion").mkdir()
        (root / "conversion" / "__init__.py").write_text("")
        (root / "conversion" / "qwen4exp.py").write_text(STUB_MODEL)
        (root / "convert_hf_to_gguf.py").write_text(STUB_SCRIPT)
        assert run(root, "model", "--outtype", "bf16") == "0 model --outtype bf16"
        assert run(root, "--merged", "model") == "1 model"
        r = subprocess.run([sys.executable, "-I", str(WRAPPER), "--llama-cpp", str(root / "none"), "m"],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "qwen4exp.py" in r.stderr
    print("ok")


if __name__ == "__main__":
    main()
