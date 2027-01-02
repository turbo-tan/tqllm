"""tqllm [serve] [--qsa | --flash-next] [--native PATH] [--foreground] [tqserve options]
                                         start the server in the background (also with no command) and return once it
                                         answers; the first run downloads the model and drafter. --foreground: stay attached
    Apple Silicon: the packaged Metal server. Linux + NVIDIA: the packaged CUDA tqserve (pip), else the Docker image (or
    --native PATH/tqserve); the driver is checked first (580+). The model is picked
    by the card's memory (Muse-Glimmer-1.5-30B TQX_M on 20 GB+, TQ_XS below), or Qwen3.8 Flash-Next with --flash-next.
    In a terminal, when the server has to start and no --model is given, tqllm lists the models already downloaded
    (with the drafter found beside each) and the default; the pick is remembered as the next default.
tqllm pull [--qsa | --flash-next]       download them only
tqllm models                             list the downloaded models (the same list the picker shows)
tqllm settings                           show the settings file path and the default model
tqllm claude | codex | opencode [--port N] [--native PATH] [args]
                                         start a coding agent pointed at the server; starts the server first when none
                                         answers on the port (it keeps running: tqllm stop); in a terminal it
                                         asks which downloaded model to serve first
tqllm stop                               stop the server tqllm started, --port N for another port (its log: ~/.cache/tqllm/server.log)
tqllm doctor                             check this machine: NVIDIA driver (580+), libcuda, the packaged tqserve, the CUDA
                                         libraries from pip, GPU memory, disk space for models
tqllm --version                          the package version
tqserve [options]                        the packaged server itself (tqserve --help)"""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import settings

MLX_REPO, TQ_REPO = "YTan2000/Qwen3.8-27B-MLX-tqLLM", "YTan2000/Qwen3.8-27B-TQ"
DRAFTER = "Qwen3.8-27B-DFlash2-MLX-4bit.gguf"
MODEL, MODEL_QSA = "Qwen3.8-27B-MLX-4bit.gguf", "Qwen3.8-27B-MLX-4bit-QSA.gguf"  # mlx-community 4-bit (+ QSA indexers)
TQ_L = "Qwen3.8-27B-TQ_L.gguf"  # 14.7 GB: the file for Macs below LARGE_MAC_GB
TQ_L_QSA = "Qwen3.8-27B-TQ_L-QSA.gguf"  # 14.8 GB: TQ_L with the QSA indexers (preferred when published)
LARGE_MAC_GB = 40
PORT = 8086  # tqserve's default


def package_version() -> str:
    try:
        from importlib.metadata import version
        return version("tqllm")
    except Exception:  # running from a source tree
        from . import __version__
        return __version__


def image_tag(version) -> str:
    """The Docker tag of a package version: 1.9.0.post1 runs the 1.9.0 image (wheel-only fixes get no image)."""
    import re
    m = re.match(r"\d+\.\d+\.\d+", version)
    return m.group(0) if m else "latest"


IMAGE = f"ghcr.io/turbo-tan/tqllm:{image_tag(package_version())}"  # the Docker fallback: the image of this release
MIN_DRIVER = 580  # CUDA 13
# Linux / NVIDIA: (repo, file) per model; files keep their repo subfolder under the models folder
TQ34S_REPO, TQ34S = "YTan2000/Qwen3.8-27B-TQ3_4S", "Qwen3.8-27B-TQ3_4S-v2.gguf"  # 24 GB cards
TQ_S = "Qwen3.8-27B-TQ_S.gguf"  # 16 GB cards
TQ_DRAFTER, TQ_VOCAB = "drafters/Qwen3.8-27B-DFlash2-TQ3.gguf", "mtp-vocab/atx_65536.txt"
# Linux / NVIDIA default: Muse-Glimmer-1.5-30B (more agent tasks solved, in less time, than Qwen3.8-27B or Qwen4-35B-A3B)
MUSE_REPO, MUSE_X_REPO = "YTan2000/Muse-Glimmer-1.5-30B-TQ", "YTan2000/Muse-Glimmer-1.5-30B-TQX"
MUSE_M = "Muse-Glimmer-1.5-30B-TQX_M.gguf"  # 20 GB and more
MUSE_XS = "Muse-Glimmer-1.5-30B-TQ_XS.gguf"  # 16 GB cards
MUSE_DRAFTER = "Muse-Glimmer-1.5-30B-assistant-Q4_0.gguf"
LARGE_CARD_GB = 20
FN_REPO = "YTan2000/Qwen3.8-Flash-Next-tqLLM"
FN_FILES = ["mixed/Qwen3.8-Flash-Next-tqLLM-00001-of-00002.gguf", "mixed/Qwen3.8-Flash-Next-tqLLM-00002-of-00002.gguf",
            "flashnext-tqllm.tqfn", "mtp-blk48-iq4.gguf", "flashnext-tokenizer.gguf", "atx_65536.txt"]


def models_dir() -> Path:
    return Path(os.environ.get("TQLLM_HOME", Path.home() / ".cache" / "tqllm")) / "models"


def state_dir() -> Path:
    return Path(os.environ.get("TQLLM_HOME", Path.home() / ".cache" / "tqllm"))


def server() -> Path:
    return Path(__file__).resolve().parent / "bin" / "tqserve"


def has_option(args, *names):
    return any(a in names or any(a.startswith(n + "=") for n in names) for a in args)


def option(args, name, default=None):
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0.0


def remote_exists(repo, f, timeout=10.0):
    """True when huggingface.co serves the file (HEAD, redirects followed); False offline or when it is missing."""
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{f}", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def model_candidates(qsa=False, ram=None):
    """Mac model files in order of preference: TQ_L-QSA (smaller, fastest past 48K), then the mlx-community 4-bit file
    (its QSA file with --qsa) on Macs with LARGE_MAC_GB or more, then TQ_L."""
    ram = ram_gb() if ram is None else ram
    out = [(TQ_REPO, TQ_L_QSA)]
    if ram >= LARGE_MAC_GB or not ram:
        out.append((MLX_REPO, MODEL_QSA if qsa else MODEL))
    out.append((TQ_REPO, TQ_L))
    return out


def pick(candidates, exists=remote_exists):
    """The first candidate already in the models folder, else the first one huggingface.co serves."""
    d = models_dir()
    for c in candidates:
        if (d / c[1]).exists():
            return c
    for c in candidates:
        if exists(*c):
            return c
    raise SystemExit("tqllm: none of " + ", ".join(f for _, f in candidates) +
                     " is downloaded or reachable on huggingface.co; check the network or pass --model PATH")


def plan(qsa=False, ram=None, exists=remote_exists):
    """(repo, file) pairs a default Mac serve needs: the best model file that is local or published, and the drafter."""
    return [pick(model_candidates(qsa, ram), exists), (MLX_REPO, DRAFTER)]


def hub_model(value, download, list_files=None):
    """A --model value of the form owner/repo/file.gguf or owner/repo (Hugging Face) as a local path, downloaded on first
    use; None when it is not one (a local path)."""
    if Path(value).exists() or value.count("/") < 1 or value.startswith(("/", ".", "~")):
        return None
    parts = value.split("/")
    if ".." not in parts and "\\" not in value and ":" not in value:
        candidate = models_dir() / value
        if candidate.exists():
            return str(candidate)
    if len(parts) == 2 and value.lower().endswith(".gguf"):
        raise SystemExit(f"tqllm: model file not found: {value} (checked local path and {models_dir() / value})")
    repo = "/".join(parts[:2])
    if len(parts) > 2:
        f = "/".join(parts[2:])
    else:
        if list_files is None:
            try:
                from huggingface_hub import list_repo_files
            except ImportError:
                raise SystemExit('huggingface_hub is missing: pip install "huggingface_hub>=0.24"')
            list_files = list_repo_files
        ggufs = [x for x in list_files(repo) if x.endswith(".gguf") and "draft" not in x.lower()]
        if not ggufs:
            raise SystemExit(
                f"tqllm: {repo} has no GGUF file (for a model folder such as EXL3 or FITQ, download it first and pass its local path with --model PATH)"
            )
        if len(ggufs) > 1:
            raise SystemExit(f"tqllm: {repo} has {len(ggufs)} model files; pick one: --model {repo}/FILE\n  " + "\n  ".join(ggufs))
        f = ggufs[0]
    from .download import safe_name
    safe_name(f)
    download([(repo, f)])
    return str(models_dir() / f)


def resolve_hub_model_arg(args, download, list_files=None):
    """Replace any Hugging Face --model / -m value (owner/repo or owner/repo/file.gguf) with its local path."""
    out = list(args)
    i = 0
    while i < len(out):
        a = out[i]
        if a in ("--model", "-m") and i + 1 < len(out):
            local = hub_model(out[i + 1], download, list_files=list_files)
            if local:
                out[i + 1] = local
            i += 2
            continue
        for prefix in ("--model=", "-m="):
            if a.startswith(prefix):
                local = hub_model(a[len(prefix):], download, list_files=list_files)
                if local:
                    out[i] = prefix + local
                break
        i += 1
    return out


def vram_gb() -> float:
    """The first NVIDIA card's memory (0 without nvidia-smi)."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return float(out[0]) / 1024 if out else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def gpu_query():
    """nvidia-smi's driver / name / memory lines ("" without a driver)."""
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def libcuda_loads() -> bool:
    try:
        import ctypes
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


def driver_problem(smi_out, libcuda_ok):
    """None when the NVIDIA driver can run tqserve, else what to fix (one message)."""
    lines = [l for l in (smi_out or "").splitlines() if l.strip()]
    if not lines:
        return ("no NVIDIA driver found (nvidia-smi is missing or sees no GPU). tqLLM on Linux needs an NVIDIA RTX 30 / 40 / 50 "
                f"or GB10 with driver {MIN_DRIVER} or newer; Ubuntu: sudo ubuntu-drivers install (or apt install "
                f"nvidia-driver-{MIN_DRIVER}), then reboot. In a container: docker run --gpus all")
    ver = lines[0].split(",")[0].strip()
    try:
        major = int(ver.split(".")[0])
    except ValueError:
        major = 0
    if major < MIN_DRIVER:
        return (f"NVIDIA driver {ver} is older than {MIN_DRIVER} (tqserve is built with CUDA 13); Ubuntu: sudo apt install "
                f"nvidia-driver-{MIN_DRIVER} (or newer), then reboot")
    if not libcuda_ok:
        return ("libcuda.so.1 (the NVIDIA driver's CUDA library) does not load although nvidia-smi works; reinstall the driver's "
                "libraries (Ubuntu: libnvidia-compute-<version>), or in a container start it with --gpus all")
    return None


def check_driver(query=None, libcuda=None):
    problem = driver_problem((query or gpu_query)(), (libcuda or libcuda_loads)())
    if problem:
        raise SystemExit("tqllm: " + problem + "\n(tqllm doctor checks the rest)")


def pip_cuda_lib_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "nvidia" / "cu13" / "lib"


CUDA_LIBS = ("libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcusolver.so.12", "libcusparse.so.12",
             "libnvJitLink.so.13")


def doctor(query=None, libcuda=None, exe=None, lib_dir=None, models=None, run=subprocess.run,
           out=sys.stdout):
    """Print one line per check; 0 when tqserve can run here."""
    query, libcuda = query or gpu_query, libcuda or libcuda_loads
    linux = sys.platform == "linux"
    rows, bad = [], 0

    def row(ok, name, detail, required=True):
        nonlocal bad
        bad += (not ok) and required
        rows.append(f"{'ok  ' if ok else ('FAIL' if required else 'note')}  {name:<16} {detail}")

    row(True, "tqllm", f"{package_version()} (Python {platform.python_version()}, {sys.platform} {platform.machine()})")
    if linux:
        smi = query()
        problem = driver_problem(smi, True)
        lines = [l for l in smi.splitlines() if l.strip()]
        row(problem is None, "NVIDIA driver", problem or "; ".join(", ".join(p.strip() for p in l.split(",")) + " MiB"
                                                                   for l in lines))
        lc = libcuda()
        row(lc, "libcuda.so.1", "loads" if lc else "does not load (the driver's CUDA library; in a container: --gpus all)")
        d = lib_dir or pip_cuda_lib_dir()
        missing = [f for f in CUDA_LIBS if not (d / f).exists()]
        row(not missing, "CUDA libs (pip)", f"{d}" if not missing else "missing " + ", ".join(missing)
            + ": pip install --force-reinstall tqllm")
    exe = exe or server()
    if not exe.exists():
        row(False, "tqserve", f"missing from the package ({exe}): pip install --force-reinstall tqllm")
    elif linux and (bad or not libcuda()):
        row(False, "tqserve", f"{exe} (not started: fix the lines above first)")
    else:
        try:
            r = run([str(exe), "--version"], capture_output=True, text=True, timeout=60)
            v = (r.stdout.strip().splitlines() or [""])[-1]
            row(r.returncode == 0, "tqserve", f"{v} ({exe})" if r.returncode == 0 else
                f"exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1]}")
        except (OSError, subprocess.SubprocessError) as e:
            row(False, "tqserve", f"does not start: {e}")
    m = models or models_dir()
    probe = m
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free / 2**30
    row(free >= 20, "disk", f"{free:.0f} GB free for models in {m} (27B: 13-17 GB, Flash-Next: 80 GB; TQLLM_HOME moves it)",
        required=False)
    if linux:
        row(bool(shutil.which("docker")), "docker", "found (needed only for --split / multi-GPU: the image)"
            if shutil.which("docker") else "not installed (optional: the packaged tqserve serves one GPU without it)",
            required=False)
    print("\n".join(rows), file=out)
    print("tqllm doctor: " + ("ready: tqllm serve" if not bad else f"{bad} problem(s) above"), file=out)
    return 1 if bad else 0


def tqserve_main():
    """The `tqserve` console script: the packaged server binary, arguments passed through."""
    exe = server()
    if not exe.exists():
        raise SystemExit(f"tqserve is missing from the package ({exe}): pip install --force-reinstall tqllm")
    if sys.platform == "linux":  # the binary needs libcuda even for --help
        check_driver()
    os.execv(str(exe), [str(exe)] + sys.argv[1:])


def chosen(skip=()):
    """[(key, (repo, file))] of the model files that settings.yaml names, the model first; empty without a model.
    skip names the keys left out: an option of the command line wins over the file, one by one."""
    s = settings.read()
    return [(k, settings.pair(s[k])) for k in ("model", "drafter", "draft_vocab") if k in s and k not in skip]


def linux_plan(vram, flash_next=False, skip=()):
    """((repo, file) pairs, tqserve arguments with paths relative to the models folder) for a Linux / NVIDIA serve.
    skip names the settings.yaml keys left out (an option of the command line wins over the file)."""
    if flash_next:
        files = [(FN_REPO, f) for f in FN_FILES]
        return files, ["--model", "flashnext-tqllm.tqfn", "--tokenizer", "flashnext-tokenizer.gguf"]
    model = (MUSE_X_REPO, MUSE_M) if vram >= LARGE_CARD_GB or not vram else (MUSE_REPO, MUSE_XS)
    files = [model, (MUSE_REPO, MUSE_DRAFTER)]
    own = chosen(skip)
    if own:
        flag = {"model": "--model", "drafter": "-md", "draft_vocab": "--draft-vocab"}
        return [f for _, f in own], [a for k, f in own for a in (flag[k], f[1])]
    files = [f for k, f in zip(("model", "drafter"), files) if k not in skip]
    args = [] if "model" in skip else ["--model", model[1]]
    args += [] if "drafter" in skip else ["-md", MUSE_DRAFTER]
    return files, args


def linux_command(args, vram=None, native=None, download=None, list_files=None):
    """The command that serves on Linux: the files of linux_plan downloaded (unless --model is given), then the Docker image
    with the models folder at /models, or a native tqserve with absolute paths."""
    download = download or fetch
    flash_next = "--flash-next" in args
    out = resolve_hub_model_arg([a for a in args if a != "--flash-next"], download, list_files=list_files)
    if has_option(out, "--model", "-m"):  # the option wins: settings.yaml is not read at all
        files, model_args, s = [], [], {}
    else:
        # the options win over the file, one by one: a drafter of the command line leaves the file's drafter and its
        # vocabulary out (the vocabulary belongs to the other drafter), unless --draft-vocab is given
        skip = tuple(k for k, given in (("drafter", has_option(out, "-md", "--model-draft")),
                                        ("draft_vocab", has_option(out, "--draft-vocab"))) if given)
        if "drafter" in skip and "draft_vocab" not in skip:
            skip += ("draft_vocab",)  # the file's vocabulary belongs to the file's drafter
        files, model_args = linux_plan(vram_gb() if vram is None else vram, flash_next, skip)
        s = settings.read()
    download(files)
    port = option(out, "--port", str(PORT))
    if not has_option(out, "--context", "-c"):
        out += ["--context", str(s.get("context", 32768 if flash_next else 65536))]
    d = models_dir()
    if native:
        rel = [str(d / a) if i % 2 and not a.startswith("-") else a for i, a in enumerate(model_args)]
        return [native] + rel + out
    rel = []
    for i, a in enumerate(model_args):
        if i % 2 and not a.startswith("-"):
            if Path(a).is_absolute():
                try:
                    a = str(Path(a).relative_to(d.resolve()))  # the models folder may be a symbolic link
                except ValueError:
                    raise SystemExit(f"tqllm: Docker sees only the files in {d}: move {a} there.")
            rel.append("/models/" + a)
        else:
            rel.append(a)
    prefixes = tuple(dict.fromkeys((str(d) + os.sep, str(d.resolve()) + os.sep)))
    rewritten = []
    for a in out:
        hit = False
        for pre in prefixes:
            if a.startswith(pre):
                rewritten.append("/models/" + a[len(pre):])
                hit = True
                break
            for opt in ("--model=", "-m="):
                if a.startswith(opt + pre):
                    rewritten.append(opt + "/models/" + a[len(opt) + len(pre):])
                    hit = True
                    break
            if hit:
                break
        if not hit:
            rewritten.append(a)
    out = rewritten
    if not has_option(out, "--host"):
        out += ["--host", "0.0.0.0"]
    if not has_option(out, "--port"):
        out += ["--port", port]
    return ["docker", "run", "--rm", "--gpus", "all", "-p", f"127.0.0.1:{port}:{port}", "-v", f"{d}:/models:ro",
            "--entrypoint", "tqserve", IMAGE] + rel + out


def fetch(files):
    d = models_dir()
    missing = [(r, f) for r, f in files if r and not (d / f).exists()]
    if not missing:
        return
    from .download import download
    d.mkdir(parents=True, exist_ok=True)
    for repo, f in missing:
        print(f"downloading {repo}/{f} -> {d} (first run only)", flush=True)
        download(repo, f, d)


def serve_args(args, ram=None, download=fetch, exists=remote_exists):
    """tqserve arguments: the default model and drafter (downloaded if missing) unless --model / -md are given, and a
    context of 65,536 unless --context is given (tqserve's own default is 2,048)."""
    out = [a for a in args if a != "--qsa"]
    given_model = has_option(args, "--model", "-m")  # the person's own model: the settings file is not read for it
    model = drafter = vocab = None
    own = []
    out = resolve_hub_model_arg(out, download)
    if has_option(out, "--model", "-m"):
        given = option(out, "--model") or option(out, "-m") or ""
        # the drafter is for Qwen3.8-27B GGUFs only; with another model tqserve ends
        if given.endswith(".gguf") and draft_base(DRAFTER).lower() in Path(given).name.lower():
            drafter = (MLX_REPO, DRAFTER)
    else:
        own = [] if "--qsa" in args else chosen()
        # the options win over the file, one by one: a drafter of the command line leaves the file's drafter and its
        # vocabulary out (the vocabulary belongs to the other drafter), unless --draft-vocab is given
        skip = set()
        if has_option(out, "-md", "--model-draft"):
            skip.add("drafter")
        if "drafter" in skip and not has_option(out, "--draft-vocab"):
            skip.add("draft_vocab")  # the file's vocabulary belongs to the file's drafter
        own = [(k, f) for k, f in own if k not in skip]
        model = next((f for k, f in own if k == "model"), None)
        drafter = next((f for k, f in own if k == "drafter"), None)
        vocab = next((f for k, f in own if k == "draft_vocab"), None)
        if not own:
            model, drafter = plan("--qsa" in args, ram, exists)
            vocab = None
    if has_option(out, "-md", "--model-draft"):  # the person's own drafter: neither the file's nor the default one
        drafter = None
    need = [f for f in (model, drafter, vocab) if f]
    download([f for f in need if f[0] is not None])  # the repo files are downloaded; the files on this disk are not
    d = models_dir()
    for pair in need:
        if pair == drafter:
            out = ["-md", str(d / pair[1])] + out
        elif pair != vocab:  # the model; the vocabulary is added below, not as a --model
            out = ["--model", str(d / pair[1])] + out
    if own and not has_option(out, "--draft-vocab"):  # the file's vocabulary, as on Linux
        if vocab:
            out += ["--draft-vocab", vocab[1] if vocab[0] is None else str(d / vocab[1])]
    if not has_option(out, "--context", "-c"):
        context = settings.read().get("context", 65536) if not given_model else 65536
        out += ["--context", str(context)]
    return out


# The model picker (#298): what is in the models folder, the drafter beside each model, the last choice
DRAFT_MARKS = ("dflash", "draft", "assistant", "mtp")  # a name token with one of these marks a drafter
NOT_MODELS = ("tokenizer", "mmproj")  # helper GGUFs (Flash-Next tokenizer, vision projectors), never served alone
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def draft_base(name):
    """The name tokens before the drafter mark (Qwen4-35B-A3B-DFlash2 -> Qwen4-35B-A3B), or None for a model."""
    toks = name.split("-")
    for i, t in enumerate(toks):
        if any(m in t.lower() for m in DRAFT_MARKS):
            return "-".join(toks[:i])
    return None


def mlx_folder(p):
    return (p / "config.json").is_file() and any(p.glob("*.safetensors"))


def cached_models(d=None):
    """Targets in the models folder: GGUF files (a split one once, by its first part) and MLX model folders
    (config.json + *.safetensors), each {name, path, size, drafter}; the drafter is the one whose name before its
    DFlash2 / assistant mark is the longest prefix of the model's name (same folder first). Sorted by name."""
    d = d or models_dir()
    found = []  # (name, path, size)
    if not d.is_dir():
        return []
    for root, dirs, files in os.walk(d):
        r = Path(root)
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        for x in [x for x in dirs if mlx_folder(r / x)]:  # checked here: os.walk does not enter a symlinked folder
            dirs.remove(x)
            found.append((x, r / x, sum(f.stat().st_size for f in (r / x).rglob("*") if f.is_file())))
        for f in sorted(files):
            if not f.endswith(".gguf") or any(x in f.lower() for x in NOT_MODELS):
                continue
            m = SPLIT.search(f)
            if m and m.group(1) != "00001":
                continue
            stem = f[:m.start()] if m else f[:-5]
            parts = [r / x for x in files if SPLIT.sub("", x) == stem and SPLIT.search(x)] if m else [r / f]
            found.append((f if not m else stem + ".gguf", r / f, sum(p.stat().st_size for p in parts)))
    drafters = [(draft_base(Path(n).stem if n.endswith(".gguf") else n), p) for n, p, _ in found]
    drafters = [(b, p) for b, p in drafters if b]
    out = []
    for name, path, size in found:
        stem = name[:-5] if name.endswith(".gguf") else name
        if draft_base(stem) is not None:
            continue
        fits = [(len(b), p.parent == path.parent, p) for b, p in drafters if stem == b or stem.startswith(b + "-")]
        best = max(fits, key=lambda x: x[:2])[2] if fits else None
        out.append({"name": name, "path": path, "size": size, "drafter": best})
    return sorted(out, key=lambda e: e["name"].lower())


def last_choice_file():
    return state_dir() / "last_model.json"


def last_choice():
    """The remembered pick: a model path that still exists, "default", or None."""
    try:
        v = json.loads(last_choice_file().read_text()).get("model")
    except (OSError, ValueError, AttributeError):
        return None
    return v if v == "default" or (isinstance(v, str) and Path(v).exists()) else None


def remember(choice):
    f = last_choice_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"model": choice}))


def default_name(mac, vram=None):
    """The file a plain serve would use, from local files only (no network): what the picker's last line offers."""
    own = chosen()
    if own:
        return Path(own[0][1][1]).name
    if mac:
        cands = model_candidates()
        return next((f for _, f in cands if (models_dir() / f).exists()), cands[0][1])
    return linux_plan(vram_gb() if vram is None else vram)[0][0][1]


def model_lines(models, last, default):
    """The numbered menu: one line per cached model (size, drafter, last used), then the default download."""
    w = max([len(e["name"]) for e in models] + [10])
    rows = []
    for i, e in enumerate(models, 1):
        mark = "  (last used)" if last == str(e["path"]) else ""
        drafter = f"drafter {e['drafter'].name}" if e["drafter"] else "no drafter"
        rows.append(f"  {i}) {e['name']:<{w}}  {e['size'] / 2**30:5.1f} GB  {drafter}{mark}")
    mark = "  (last used)" if last == "default" else ""
    how = "already here" if (models_dir() / default).exists() else "downloaded on first use"
    rows.append(f"  {len(models) + 1}) the default: {default} ({how}){mark}")
    return rows


def pick_args(e, mac, args=()):
    """tqserve arguments for a picked model: --model and the paired drafter (-md, unless the user gave one), plus the TQ
    drafter's vocabulary on Linux. serve_args adds no second drafter when -md is given."""
    if e is None:
        return []
    out = ["--model", str(e["path"])]
    # the Mac engine reads a Qwen4 drafter from a folder, not from a GGUF: the model's own MTP head drafts then
    unread = mac and e["drafter"] and e["name"].lower().startswith("qwen4") and e["drafter"].suffix == ".gguf"
    if e["drafter"] and not unread and not has_option(args, "-md", "--model-draft"):
        out += ["-md", str(e["drafter"])]
        vocab = models_dir() / TQ_VOCAB
        if not mac and e["drafter"] == models_dir() / TQ_DRAFTER and vocab.exists():
            out += ["--draft-vocab", str(vocab)]
    return out


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose_model(args, mac, ask=input, out=sys.stderr, tty=None, default=None):
    """Extra tqserve arguments from the model picker: a numbered menu of the cached models when a terminal is attached,
    no --model / --qsa / --flash-next is given and the cache holds a model; [] (today's default) otherwise. settings.yaml
    names the model of the last line whatever was used last; picking it returns [] so that the file's model, drafter and
    vocabulary are used. The last pick is remembered."""
    if not (interactive() if tty is None else tty) or has_option(args, "--model", "-m", "--qsa", "--flash-next"):
        return []
    models = cached_models()
    if not models:
        return []
    last = last_choice()
    own = chosen()
    if own:  # settings.yaml names the model: the last line is it, whatever was used last
        default = Path(own[0][1][1]).name
        pre = len(models) + 1
    else:
        default = default or default_name(mac)
        pre = next((i for i, e in enumerate(models, 1) if str(e["path"]) == last), None)
        if pre is None:
            pre = len(models) + 1 if last == "default" else next(
                (i for i, e in enumerate(models, 1) if e["path"].name == default), 1)
    print(f"tqllm: models in {models_dir()}:", file=out)
    print("\n".join(model_lines(models, last, default)), file=out, flush=True)
    for _ in range(3):
        try:
            a = ask(f"choose a model [{pre}]: ").strip()
        except EOFError:
            a = ""
        if not a:
            n = pre
        elif a.isdigit() and 1 <= int(a) <= len(models) + 1:
            n = int(a)
        else:
            print(f"tqllm: type a number from 1 to {len(models) + 1}", file=out)
            continue
        e = models[n - 1] if n <= len(models) else None
        remember(str(e["path"]) if e else "default")
        # the file's model: its own drafter and vocabulary; real paths on both sides (the file keeps one, a Mac's /var is a link)
        if own and (e is None or e["path"].resolve() == (models_dir() / own[0][1][1]).resolve()):
            return []
        if e and not mac and e["path"].name == default:  # Linux: the default file keeps linux_plan's drafter + vocab
            return []
        if e and not mac and e["path"] == models_dir() / FN_FILES[0]:  # Flash-Next is served by its manifest
            return ["--flash-next"]
        return pick_args(e, mac, args)
    raise SystemExit("tqllm: no model chosen")


def list_models(mac, out=sys.stdout, default=None):
    """tqllm models: the picker's list, without a prompt."""
    models = cached_models()
    print(f"models in {models_dir()} (TQLLM_HOME moves it):", file=out)
    if not models:
        print("  (none yet: tqllm pull, or tqllm serve downloads the default)", file=out)
    print("\n".join(model_lines(models, last_choice(), default or default_name(mac))), file=out)
    return 0


AGENTS = ("claude", "codex", "opencode")
OPENCODE_MODEL = "tqllm/qwen3.8-27b"


def opencode_model(model=None):
    """OpenCode's tqllm/<id> for the served model (the picked one), the default id when the server reports none."""
    return f"tqllm/{model}" if model else OPENCODE_MODEL


def opencode_config(port, model=None):
    """OpenCode's provider entry for the local server (OpenAI-compatible chat completions), named after the served model."""
    mid = opencode_model(model).split("/", 1)[1]
    return {"$schema": "https://opencode.ai/config.json",
            "provider": {"tqllm": {"npm": "@ai-sdk/openai-compatible", "name": "tqLLM",
                                   "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                                   "models": {mid: {"name": f"{mid} (tqLLM)"}}}}}


def agent_env(name, port, env=None, model=None):
    """The environment that points a coding agent at the local server: Claude Code at /v1/messages, Codex at
    /v1/responses, OpenCode at /v1/chat/completions through a generated config (all served by tqserve)."""
    e = dict(os.environ if env is None else env)
    base = f"http://127.0.0.1:{port}"
    if name == "claude":
        e.update(ANTHROPIC_BASE_URL=base, ANTHROPIC_AUTH_TOKEN="tqllm")
        if model:  # the served model for every Claude Code role, over a model name left in the shell or its settings
            e.update({k: model for k in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                                         "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL")})
    elif name == "codex":
        e.update(OPENAI_BASE_URL=base + "/v1", OPENAI_API_KEY="tqllm")
    elif name == "opencode":
        cfg = state_dir() / "opencode.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps(opencode_config(port, model), indent=2))
        e.update(OPENCODE_CONFIG=str(cfg))
    else:
        raise SystemExit(f"no launcher for {name!r}: tqllm " + " | tqllm ".join(AGENTS))
    return e


def server_context(port, timeout=3.0):
    """Positions per request that the server on the port reports at /health (tqserve 1.5.0+), or None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            n = json.load(r).get("context")
        return int(n) if n else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def claude_settings(port, model, context=None):
    """Claude Code settings that point it at the local server. Passed with --settings: command-line settings rank above
    ~/.claude/settings.json, whose env block (e.g. another gateway's ANTHROPIC_BASE_URL / ANTHROPIC_MODEL) would otherwise
    override the environment tqllm sets."""
    env = {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_AUTH_TOKEN": "tqllm", "ANTHROPIC_API_KEY": "tqllm"}
    if model:
        env.update({k: model for k in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                                       "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL")})
    if context:  # Claude Code does not know the served model's window (it would assume 200K): compact at the server's
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(context)
    out = {"env": env}
    if model:
        out["model"] = model
    return json.dumps(out, separators=(",", ":"))


def agent_args(name, args, model=None, port=PORT, context=None):
    """OpenCode starts on the tqLLM model; Claude Code on the served model with settings that point it at the local
    server (unless the user passes their own --model / --settings)."""
    if name == "opencode" and not has_option(args, "-m", "--model"):
        return ["-m", opencode_model(model)] + list(args)
    if name == "claude":
        out = list(args)
        if model and not has_option(args, "--model"):
            out = ["--model", model] + out
        if not has_option(args, "--settings"):
            out = ["--settings", claude_settings(port, model, context)] + out
        else:
            print("tqllm: your --settings is used as given; it must point Claude Code at "
                  f"http://127.0.0.1:{port}", file=sys.stderr)
        return out
    return list(args)


def served_model(port, timeout=3.0):
    """(model id, owner) that the server on the port reports at /v1/models, or None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            first = json.load(r)["data"][0]
        return str(first.get("id", "")), str(first.get("owned_by", ""))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def tqllm_model(port, cmd, served=served_model):
    """The model id of tqLLM's server on the port; stops when another program answers there."""
    info = served(port)
    if info is None or info[1] != "tqllm":
        what = f"it serves {info[0]!r}" if info else "it does not answer /v1/models"
        raise SystemExit(f"tqllm: port {port} is not tqLLM's server ({what}); stop that server, or run tqllm {cmd} --port N")
    return info[0]


def healthy(port, timeout=2.0):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def server_command(args, mac, native=None):
    """The serve command line (tqllm serve's), for this machine."""
    if mac:
        exe = server()
        if not exe.exists():
            raise SystemExit(f"tqserve is missing from the package ({exe}): reinstall: curl -fsSL https://tqllm.com/install.sh | bash")
        return [str(exe)] + serve_args(args)
    if sys.platform != "linux":
        raise SystemExit("tqllm serve runs on Apple Silicon Macs and on Linux with an NVIDIA card")
    check_driver()
    if not native and server().exists():  # pip install tqllm on Linux: the packaged CUDA tqserve
        native = str(server())
    if not native and not shutil.which("docker"):
        raise SystemExit("Docker is not installed: install it with the NVIDIA container toolkit, or pass --native PATH/tqserve")
    return linux_command(args, native=native)


def pid_file(port=PORT) -> Path:
    """The record of the server tqllm started on this port."""
    return state_dir() / ("server.pid" if port == PORT else f"server-{port}.pid")


def process_command(pid):
    """The command line of a live process ('' when it is gone)."""
    return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout.strip()


def recorded_server(port=PORT, command=process_command):
    """The pid of the server tqllm started on the port, while it lives (loading included); None otherwise. The command is
    checked: after a reboot the number can belong to another program."""
    try:
        pid = int(pid_file(port).read_text())
    except (OSError, ValueError):
        return None
    c = command(pid)
    return pid if "tqserve" in c or "tqllm" in c else None


def ensure_server(port, start, is_up=healthy, wait=1800.0, poll=2.0, out=sys.stderr, recorded=recorded_server):
    """Nothing when a server answers on the port; otherwise start(port) launches one in the background and this waits for
    /health (the first run downloads the model first, in start). A server tqllm started that is
    still loading is waited for, not started twice. Returns True when it started one."""
    if is_up(port):
        return False
    loading = recorded(port)
    if loading:  # a second one could not take the port, and its pid would replace the first one's record
        proc = None
        print(f"tqllm: the server on port {port} is still loading (pid {loading}); waiting for it", file=out, flush=True)
    else:
        proc = start(port)
        print(f"tqllm: starting the server on port {port} (log: {state_dir() / 'server.log'})", file=out, flush=True)
    t0 = time.monotonic()
    while not is_up(port):
        if loading and not recorded(port):
            raise SystemExit(f"tqllm: the server exited while loading; see {state_dir() / 'server.log'}")
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"tqllm: the server exited (code {proc.returncode}); see {state_dir() / 'server.log'}")
        if time.monotonic() - t0 > wait:
            raise SystemExit(f"tqllm: no server on port {port} after {wait:.0f} s; see {state_dir() / 'server.log'}")
        time.sleep(poll)
    print(f"tqllm: server ready in {time.monotonic() - t0:.0f} s (it keeps running: tqllm stop)", file=out, flush=True)
    return not loading


def start_background(port, mac, native=None, args=()):
    """Launch the server detached, output to state_dir()/server.log, pid in pid_file(port)."""
    cmd = server_command(list(args) + ["--port", str(port)], mac, native)
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / "server.log", "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    pid_file(port).write_text(str(proc.pid))
    return proc


def stop_server(port=PORT, recorded=recorded_server, is_up=healthy, wait=30.0, poll=0.2):
    """Stop the server tqllm started on the port and wait until it is gone; the record stays while it lives."""
    pid = recorded(port)
    if not pid:
        pid_file(port).unlink(missing_ok=True)
        if is_up(port):
            print(f"tqllm: a server answers on port {port}, but tqllm has no record of starting it; "
                  f"find it with: lsof -nP -iTCP:{port} -sTCP:LISTEN")
        else:
            print("tqllm: no server started by tqllm")
        return 1
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    t0 = time.monotonic()
    while recorded(port) == pid:
        if time.monotonic() - t0 > wait:
            print(f"tqllm: the server (pid {pid}) is still stopping after {wait:.0f} s; to end it at once: kill -9 -- -{pid}")
            return 1
        time.sleep(poll)
    pid_file(port).unlink(missing_ok=True)
    print(f"tqllm: stopped the server (pid {pid})")
    return 0


def without(args, name):
    return [a for i, a in enumerate(args) if a != name and (i == 0 or args[i - 1] != name) and not a.startswith(name + "=")]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-V", "--version"):
        print(f"tqllm {package_version()}")
        return 0
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__ + f"\nmodels: {models_dir()} (TQLLM_HOME overrides)")
        return 0
    if not argv or argv[0].startswith("-"):  # no command: serve, options included (tqllm --qsa)
        argv = ["serve"] + argv
    cmd, rest = argv[0], argv[1:]
    mac = sys.platform == "darwin" and platform.machine() == "arm64"
    if cmd == "pull":
        if mac:
            own = chosen()
            fetch([f for _, f in own] if own else plan("--qsa" in rest))  # a pair with no repo is a file on this disk
        else:
            fetch(linux_plan(vram_gb(), "--flash-next" in rest)[0])
        print("done: tqllm serve" + "".join(f" {x}" for x in ("--qsa", "--flash-next") if x in rest))
        return 0
    if cmd == "stop":
        return stop_server(int(option(rest, "--port", PORT)))
    if cmd == "doctor":
        return doctor()
    if cmd == "models":
        return list_models(mac)
    if cmd == "settings":
        p = settings.create()
        print(p)
        print(f"default model: {default_name(mac)}" + (" (from settings.yaml)" if chosen() else " (chosen for this computer)"))
        return 0
    if cmd == "serve":
        native = None if mac else option(rest, "--native")
        args = without(rest, "--native")
        if "--foreground" in args:  # attached: the server's own output, Ctrl+C stops it
            args = [a for a in args if a != "--foreground"]
            line = server_command(args + choose_model(args, mac), mac, native)
            os.execvp(line[0], line)
        port = int(option(args, "--port", PORT))
        extra = without(args, "--port")
        if not ensure_server(port, lambda p: start_background(p, mac, native, extra + choose_model(extra, mac))):
            print(f"tqllm: a server already answers on port {port} (tqllm stop ends one tqllm started)")
        print(f"tqllm: serving http://127.0.0.1:{port}/v1 (chat: http://127.0.0.1:{port}/, monitor: /monitor); stop: tqllm stop; log: {state_dir() / 'server.log'}")
        return 0
    if cmd in AGENTS:
        port = int(option(rest, "--port", PORT))
        native = None if mac else option(rest, "--native")
        args = without(without(rest, "--port"), "--native")
        exe = shutil.which(cmd)
        if not exe:
            raise SystemExit(f"{cmd} is not installed (it is a separate tool); install it, then run tqllm {cmd}")
        ensure_server(port, lambda p: start_background(p, mac, native, choose_model([], mac)))
        model = tqllm_model(port, cmd)
        context = server_context(port) if cmd == "claude" else None
        os.execve(exe, [exe] + agent_args(cmd, args, model, port, context), agent_env(cmd, port, model=model))
    raise SystemExit(f"unknown command {cmd!r}: tqllm serve | pull | models | settings | stop | doctor | " + " | ".join(AGENTS))


if __name__ == "__main__":
    sys.exit(main())
