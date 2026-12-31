"""Settings file for tqllm: python/tqllm/settings.py."""
import os
import sys
from pathlib import Path

KEYS = ("model", "drafter", "draft_vocab", "context")

# (model, drafter) shown in the file: what this kind of computer can load. Metal reads the MLX files, not the TQX one.
EXAMPLES = {
    "darwin": ("YTan2000/Qwen3.8-27B-MLX-tqLLM/Qwen3.8-27B-MLX-4bit.gguf",
               "YTan2000/Qwen3.8-27B-MLX-tqLLM/Qwen3.8-27B-DFlash2-MLX-4bit.gguf"),
    "linux": ("YTan2000/Muse-Glimmer-1.5-30B-TQX/Muse-Glimmer-1.5-30B-TQX_M.gguf",
              "YTan2000/Muse-Glimmer-1.5-30B-TQ/Muse-Glimmer-1.5-30B-assistant-Q4_0.gguf"),
}

_TEXT = """# tqLLM settings. Remove the # in front of a line to use it.
# Options on the command line come first, then this file, then the choice for your computer.
# The model to start, owner/repo/folder/file.gguf on Hugging Face or the full path of a file on this computer.
# model: {model}
# The drafter that goes with it, owner/repo/folder/file.gguf or the full path of a file here; needs model.
# drafter: {drafter}
# The drafter's vocabulary, owner/repo/folder/file.txt or the full path of a file here; needs model.
# draft_vocab: /home/me/models/atx_65536.txt
# The context to serve, a whole number of tokens, 1024 or more.
# context: 65536
"""


def template(platform=sys.platform):
    model, drafter = EXAMPLES.get(platform, EXAMPLES["linux"])
    return _TEXT.format(model=model, drafter=drafter)


def path():
    home = os.environ.get("TQLLM_HOME")
    if home:
        return Path(home) / "settings.yaml"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "tqllm" / "settings.yaml"


def read():
    file = path()
    if not file.exists():
        return {}
    try:
        import yaml
    except ImportError:
        raise SystemExit("tqllm: PyYAML is missing: pip install pyyaml")
    try:
        data = yaml.safe_load(file.read_text())
    except Exception as exc:
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            raise SystemExit(f"tqllm: {file} is broken YAML at line {mark.line + 1}.")
        raise SystemExit(f"tqllm: {file} is broken YAML.")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"tqllm: {file} is not a mapping.")
    out = {}
    for key, value in data.items():
        if key not in KEYS:
            raise SystemExit(f"tqllm: {file} has unknown key {key!r}.")
        if key == "context":
            if isinstance(value, bool) or not isinstance(value, int) or value < 1024:
                raise SystemExit(f"tqllm: {file} key 'context' is not a whole number of 1024 or more.")
            out[key] = value
            continue
        if not isinstance(value, str):
            raise SystemExit(f"tqllm: {file} key {key!r} is not text.")
        value = value.strip()
        if value:
            out[key] = value
    if ("drafter" in out or "draft_vocab" in out) and "model" not in out:
        raise SystemExit(f"tqllm: {file} key drafter or draft_vocab needs model.")
    return out


def pair(value):
    if value.startswith("/") or value.startswith("~"):
        file = Path(value).expanduser()
        if not file.is_file():
            raise SystemExit(f"tqllm: {value} does not exist.")
        return (None, str(file.resolve()))
    parts = value.split("/")
    if len(parts) < 3:
        raise SystemExit(f"tqllm: {value} is not owner/repo/folder/file.gguf or /path/file.gguf.")
    return ("/".join(parts[:2]), "/".join(parts[2:]))


def create():
    file = path()
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(template())
    return file
