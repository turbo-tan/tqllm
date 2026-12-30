#!/usr/bin/env python3
"""Verify the public Qwen4-35B-A3B MHSP v2 sample page against tqserve.

Offline mode (no GPU, no network):
  python3 tools/mongrelkv/check_qwen4_sample.py --check-offline

Download and verify the SHA-256-pinned .mhsp binary:
  python3 tools/mongrelkv/check_qwen4_sample.py --page-dir /tmp/mk_pages --download

Run live 3-way check against a running tqserve instance serving stock Qwen/Qwen4-35B-A3B:
  python3 tools/mongrelkv/check_qwen4_sample.py --page-dir /tmp/mk_pages --url http://127.0.0.1:8086
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "qwen4_sample.json"

MHSP_MAGIC = b"MHSP"
# Canonical hybrid envelope (152 B):
# magic[4], version u16, flags u16, header_bytes u32, payload_bytes u32, n_pos u32, tmax u32,
# model_fp[32], tokenizer_fp[32], adapter_fp[32], prefix_token_sha256[32]
HYBRID_ENV_STRUCT = struct.Struct("<4sHHIIII32s32s32s32s")
# Canonical MHSP fixed header (76 B):
# hidden, n_layers, n_qsa, n_gdn, n_kv_heads, head_dim, idx_hd, idx_kpool, ple_index, hc,
# gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv, ple_conv_k, ple_ngram, vocab (18 x u32),
# kv_type, has_mtp, enable_thinking, reserved (4 x u8)
MHSP_HDR_STRUCT = struct.Struct("<18I4B")
MHSP_HEADER_BYTES = HYBRID_ENV_STRUCT.size + MHSP_HDR_STRUCT.size  # 228 bytes
MHSP_FLAG_RECURRENT_MASK = 0x000E
MHSP_FLAG_RECURRENT_INT8_G32 = 0x0002
MHSP_FLAG_RECURRENT_BF16 = 0x0004

# Deterministic neutral distractor tables for the > 2,048-token QSA sparse-attention check.
APPENDIX_SITES = (
    "north-bay-1", "south-ridge-2", "east-basin-3", "west-mesa-4",
    "central-yard-5", "harbor-annex-6", "upland-hall-7",
)
APPENDIX_SUBSYSTEMS = (
    "top-of-rack switch", "power distribution unit", "chilled-water manifold",
    "backup tape library", "out-of-band console", "optical transceiver trunk",
    "thermal sensor array", "uninterruptible battery bank", "chassis fan tray",
    "time-sync oscillator", "ingress firewall blade",
)
APPENDIX_ACTIONS = (
    "completed scheduled firmware inspection", "verified redundant failover path",
    "rotated diagnostic log archive", "calibrated voltage telemetry rails",
    "balanced airflow pressure dampers", "validated fiber attenuation margins",
    "audited breaker load distribution", "tested cold-spare cutover timing",
    "flushed stale routing table entries",
)
APPENDIX_OUTCOMES = (
    "within nominal operating band; next review deferred to standard window",
    "passed automated self-test with zero hardware faults recorded",
    "matched baseline calibration profile after single verification pass",
    "cleared advisory threshold without requiring manual intervention",
    "confirmed stable thermal and link metrics across all channels",
)


def build_operations_appendix(n_entries: int) -> str:
    lines = ["# Routine Infrastructure Maintenance Appendix"]
    for i in range(n_entries):
        site = APPENDIX_SITES[i % len(APPENDIX_SITES)]
        rack = f"R{((i * 3) % 24) + 1:02d}"
        ticket = f"OPS-{3101 + i * 7}"
        sub = APPENDIX_SUBSYSTEMS[i % len(APPENDIX_SUBSYSTEMS)]
        act = APPENDIX_ACTIONS[i % len(APPENDIX_ACTIONS)]
        out = APPENDIX_OUTCOMES[i % len(APPENDIX_OUTCOMES)]
        temp = 19.5 + (i % 9) * 0.4
        load = 28 + (i * 5) % 45
        lat = 0.85 + (i % 13) * 0.07
        lines.append(
            f"- Log {i + 1:03d} (site {site}, rack {rack}, ticket {ticket}): "
            f"{sub} {act} (ambient {temp:.1f} C, load {load}%, latency {lat:.2f} ms); {out}."
        )
    return "\n".join(lines)


def resolve_check_prompts(chk: dict, forbidden_needles: tuple = ()) -> tuple:
    n_entries = int(chk.get("appendix_entries", 0))
    if n_entries <= 0:
        return chk["completions_suffix"], chk["user_message"]
    appendix = build_operations_appendix(n_entries)
    actual_sha = hashlib.sha256(appendix.encode("utf-8")).hexdigest()
    expected_sha = chk.get("appendix_sha256", "")
    if expected_sha and actual_sha != expected_sha:
        raise SystemExit(
            f"appendix sha256 mismatch for check {chk['id']}: got {actual_sha}, expected {expected_sha}"
        )
    low = appendix.lower()
    for tok in ("helios", "kestrel") + tuple(n.lower() for n in forbidden_needles):
        if tok and tok in low:
            raise SystemExit(f"distractor appendix for check {chk['id']} leaked forbidden token {tok!r}")
    lead = chk.get("appendix_lead", "")
    user_msg = f"{lead}{appendix}\n\n{chk['user_message']}"
    suffix = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    return suffix, user_msg


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    prompt_path = HERE / manifest["prompt"]["file"]
    prompt_bytes = prompt_path.read_bytes()
    actual_sha = hashlib.sha256(prompt_bytes).hexdigest()
    expected_sha = manifest["prompt"]["sha256"]
    if actual_sha != expected_sha:
        raise SystemExit(
            f"prompt sha256 mismatch for {prompt_path}: got {actual_sha}, expected {expected_sha}"
        )
    if len(prompt_bytes) != manifest["prompt"]["bytes"]:
        raise SystemExit(
            f"prompt size mismatch for {prompt_path}: got {len(prompt_bytes)}, expected {manifest['prompt']['bytes']}"
        )
    needles = tuple(c["expected_substring"] for c in manifest["checks"])
    for chk in manifest["checks"]:
        resolve_check_prompts(chk, needles)
    return manifest, prompt_bytes.decode("utf-8")


def verify_mhsp_file(page_path: pathlib.Path, manifest: dict, display_path: pathlib.Path = None) -> None:
    if not page_path.is_file():
        raise SystemExit(f"MHSP page file not found: {page_path}")
    size = page_path.stat().st_size
    exp_size = manifest["page"]["bytes"]
    exp_sha = manifest["page"]["sha256"]
    actual_sha = sha256_file(page_path)
    if exp_size and size != exp_size:
        raise SystemExit(f"page size mismatch: got {size} bytes, expected {exp_size}")
    if exp_sha and actual_sha != exp_sha:
        raise SystemExit(f"page sha256 mismatch: got {actual_sha}, expected {exp_sha}")

    with page_path.open("rb") as f:
        head = f.read(MHSP_HEADER_BYTES)
    if len(head) < MHSP_HEADER_BYTES:
        raise SystemExit(f"page file too small ({len(head)} bytes) for MHSP header ({MHSP_HEADER_BYTES} bytes)")
    (
        magic,
        version,
        flags,
        header_bytes,
        payload_bytes,
        n_pos,
        tmax,
        _model_fp,
        _tok_fp,
        _adapter_fp,
        tok_sha_raw,
    ) = HYBRID_ENV_STRUCT.unpack_from(head, 0)
    if magic != MHSP_MAGIC:
        raise SystemExit(f"unexpected MHSP magic {magic!r}, expected {MHSP_MAGIC!r}")
    if header_bytes != MHSP_HEADER_BYTES:
        raise SystemExit(f"unexpected MHSP header_bytes {header_bytes}, expected {MHSP_HEADER_BYTES}")
    if header_bytes + payload_bytes != size:
        raise SystemExit(
            f"MHSP framed length {header_bytes + payload_bytes} does not match file size {size}"
        )
    (
        hidden,
        n_layers,
        n_qsa,
        n_gdn,
        n_kv_heads,
        head_dim,
        idx_hd,
        idx_kpool,
        ple_index,
        hc,
        gdn_nk,
        gdn_nv,
        gdn_dk,
        gdn_dv,
        gdn_dconv,
        ple_conv_k,
        ple_ngram,
        vocab_size,
        kv_type,
        has_mtp,
        enable_thinking,
        _reserved,
    ) = MHSP_HDR_STRUCT.unpack_from(head, HYBRID_ENV_STRUCT.size)
    tok_sha = tok_sha_raw.hex()
    rec_bits = flags & MHSP_FLAG_RECURRENT_MASK
    rec_quant = (
        "FP32" if version == 1
        else ("Int8Group32" if rec_bits == MHSP_FLAG_RECURRENT_INT8_G32
              else ("Bf16" if rec_bits == MHSP_FLAG_RECURRENT_BF16 else f"unknown(0x{flags:x})"))
    )

    kv_type_name = "F16" if kv_type == 0 else ("Q8_0" if kv_type == 1 else f"unknown({kv_type})")
    m = manifest["model"]
    p = manifest["prompt"]
    checks = [
        ("version", version, manifest["page"]["version"]),
        ("kv_type", kv_type_name, manifest["page"]["kv_type"]),
        ("rec_quant", rec_quant, manifest["page"]["rec_quant"]),
        ("n_pos", n_pos, p["n_tokens"]),
        ("hidden", hidden, m["hidden_size"]),
        ("n_layers", n_layers, m["n_layers"]),
        ("n_qsa", n_qsa, m["n_qsa"]),
        ("n_gdn", n_gdn, m["n_gdn"]),
        ("n_kv_heads", n_kv_heads, m["qsa_kv_heads"]),
        ("head_dim", head_dim, m["qsa_head_dim"]),
        ("idx_hd", idx_hd, m["idx_head_dim"]),
        ("idx_kpool", idx_kpool, m["idx_pool_stride"]),
        ("ple_index", ple_index, m["ple_index"]),
        ("hc", hc, m["hc_mult"]),
        ("gdn_nk", gdn_nk, m["gdn_nk"]),
        ("gdn_nv", gdn_nv, m["gdn_nv"]),
        ("gdn_dk", gdn_dk, m["gdn_dk"]),
        ("gdn_dv", gdn_dv, m["gdn_dv"]),
        ("gdn_dconv", gdn_dconv, m["gdn_dconv"]),
        ("ple_conv_k", ple_conv_k, m["ple_conv_k"]),
        ("ple_ngram", ple_ngram, m["ple_ngram"]),
        ("vocab_size", vocab_size, m["vocab_size"]),
        ("has_mtp", has_mtp, 1 if manifest["page"]["has_mtp"] else 0),
        ("enable_thinking", enable_thinking, 0),
        ("prefix_token_sha256", tok_sha, p["prefix_token_le32_sha256"]),
    ]
    for name, got, want in checks:
        if got != want:
            raise SystemExit(f"MHSP header mismatch for {name}: got {got!r}, expected {want!r}")
    shown = display_path if display_path is not None else page_path
    print(
        f"MHSP verified: {shown} ({size:,} bytes, v{version}, kv_type={kv_type}, "
        f"rec_quant={rec_quant}, n_pos={n_pos}, tmax={tmax}, sha256={actual_sha[:16]}...)"
    )


def download_page(page_dir: pathlib.Path, manifest: dict) -> pathlib.Path:
    url = manifest["page"]["download_url"]
    filename = manifest["page"]["filename"]
    dst = page_dir / filename
    if dst.is_file():
        verify_mhsp_file(dst, manifest)
        return dst
    if not url:
        raise SystemExit(
            "No download_url is published in qwen4_sample.json yet. "
            "Pass --page-file PATH to a locally exported MHSP page."
        )
    page_dir.mkdir(parents=True, exist_ok=True)
    tmp = page_dir / (filename + ".part")
    print(f"Downloading {url} -> {dst}")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
        verify_mhsp_file(tmp, manifest, display_path=dst)
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def http_json(url: str, payload=None, timeout: float = 120.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {e.code} from {url}: {body}") from e


def run_live_check(base_url: str, page_filename: str, manifest: dict, prompt_text: str, also_chat: bool) -> None:
    base = base_url.rstrip("/")
    props = http_json(f"{base}/props")
    print(
        f"/props: supports_mongrel_kv={props.get('supports_mongrel_kv')} "
        f"format={props.get('mongrel_kv_format')!r} "
        f"attn_layers={len(props.get('mongrel_kv_attn_layers', []))} "
        f"recr_layers={len(props.get('mongrel_kv_recr_layers', []))}"
    )
    if not props.get("supports_mongrel_kv") or props.get("mongrel_kv_format") != "mhsp":
        raise SystemExit(
            "Server does not advertise MHSP MongrelKV support. Start tqserve (built with "
            "-DTQLLM_MONGRELKV=ON) using --enable-mongrel-kv-dir DIR --kv bf16 --reasoning off."
        )

    def ask_completions(prompt_str: str, mk_obj=None) -> tuple:
        body = {
            "model": "tqllm",
            "prompt": prompt_str,
            "temperature": 0.0,
            "max_tokens": 32,
            "stop": ["<|im_end|>"],
        }
        if mk_obj is not None:
            body["mongrel_kv"] = mk_obj
        res = http_json(f"{base}/v1/completions", body)
        text = res["choices"][0]["text"].strip()
        ptok = res.get("usage", {}).get("prompt_tokens", -1)
        pms = res.get("timings", {}).get("prompt_ms", -1.0)
        return text, ptok, pms

    no_page_hits = 0
    cold_hits = 0
    mk_hits = 0
    exact_matches = 0
    exp_sha = manifest["page"]["sha256"]
    prefix_n_tokens = int(manifest["prompt"]["n_tokens"])
    needles = tuple(c["expected_substring"] for c in manifest["checks"])

    for chk in manifest["checks"]:
        cid = chk["id"]
        suffix, _ = resolve_check_prompts(chk, needles)
        needle = chk["expected_substring"]
        min_total = int(chk.get("min_total_tokens", 0))

        # 1. Baseline without page or document (expected 0/N).
        base_prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" + suffix
        ans_none, ptok_none, _ = ask_completions(base_prompt, None)
        hit_none = needle in ans_none
        no_page_hits += int(hit_none)

        # 2. Cold full-prompt reference (prefix + suffix, expected N/N).
        ans_cold, ptok_cold, ms_cold = ask_completions(prompt_text + suffix, None)
        hit_cold = needle in ans_cold
        cold_hits += int(hit_cold)

        # 3. Hydrated MHSP v2 page (suffix only + mongrel_kv, expected N/N).
        mk_obj = {"page_path": page_filename}
        if exp_sha:
            mk_obj["expected_sha256"] = exp_sha
        ans_mk, ptok_mk, ms_mk = ask_completions(suffix, mk_obj)
        hit_mk = needle in ans_mk
        mk_hits += int(hit_mk)
        if ans_mk == ans_cold:
            exact_matches += 1

        mk_total = prefix_n_tokens + ptok_mk
        qsa_note = f", total={mk_total} (>2048 QSA)" if min_total > 2048 else ""
        print(
            f"[{cid}] expected={needle!r}\n"
            f"  no_page  (ptok={ptok_none:4d}): {ans_none!r} (hit={hit_none})\n"
            f"  cold_txt (ptok={ptok_cold:4d}, {ms_cold:6.1f} ms): {ans_cold!r} (hit={hit_cold})\n"
            f"  mhsp_v2  (ptok={ptok_mk:4d}{qsa_note}, {ms_mk:6.1f} ms): "
            f"{ans_mk!r} (hit={hit_mk}, exact_match={ans_mk == ans_cold})"
        )
        if min_total > 0 and (ptok_cold < min_total or mk_total < min_total):
            raise SystemExit(
                f"Check {cid} did not reach min_total_tokens={min_total}: "
                f"cold_ptok={ptok_cold}, mhsp_total={mk_total} ({prefix_n_tokens} + {ptok_mk})"
            )

    chat_hits = 0
    if also_chat:
        for chk in manifest["checks"]:
            _, user_msg = resolve_check_prompts(chk, needles)
            mk_obj = {"page_path": page_filename}
            if exp_sha:
                mk_obj["expected_sha256"] = exp_sha
            body = {
                "model": "tqllm",
                "messages": [{"role": "user", "content": user_msg}],
                "temperature": 0.0,
                "max_tokens": 32,
                "mongrel_kv": mk_obj,
            }
            res = http_json(f"{base}/v1/chat/completions", body)
            text = (res["choices"][0]["message"].get("content") or "").strip()
            hit = chk["expected_substring"] in text
            chat_hits += int(hit)
            print(f"[chat:{chk['id']}] {text!r} (hit={hit})")
        print(f"Summary (/v1/chat/completions + MHSP): {chat_hits}/{len(manifest['checks'])}")

    n = len(manifest["checks"])
    print(
        f"Summary (/v1/completions): no_page={no_page_hits}/{n}, cold_full={cold_hits}/{n}, "
        f"mhsp_hydrated={mk_hits}/{n}, exact_greedy_match={exact_matches}/{n}"
    )
    if no_page_hits != 0 or cold_hits != n or mk_hits != n or (also_chat and chat_hits != n):
        raise SystemExit("Live Qwen4 MHSP verification failed.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download, verify, and test the public Qwen4 MHSP v2 sample page.")
    ap.add_argument("--check-offline", action="store_true", help="Verify tracked prompt and manifest only.")
    ap.add_argument("--page-dir", type=pathlib.Path, help="Directory holding (or receiving) the .mhsp page.")
    ap.add_argument("--page-file", type=pathlib.Path, help="Explicit path to a local .mhsp page file.")
    ap.add_argument("--download", action="store_true", help="Download the pinned .mhsp asset into --page-dir.")
    ap.add_argument("--url", help="Base URL of running tqserve (e.g. http://127.0.0.1:8086).")
    ap.add_argument("--also-chat", action="store_true", help="Also run /v1/chat/completions with the MHSP page.")
    args = ap.parse_args()

    manifest, prompt_text = load_manifest()
    print(
        f"Manifest ok: model={manifest['model']['name']}, prompt={manifest['prompt']['n_tokens']} tokens "
        f"(sha256={manifest['prompt']['sha256'][:16]}...), checks={len(manifest['checks'])}"
    )
    if args.check_offline:
        return 0

    page_path = args.page_file
    already_verified = False
    if page_path is None and args.page_dir is not None:
        if args.download:
            page_path = download_page(args.page_dir, manifest)
            already_verified = True
        else:
            page_path = args.page_dir / manifest["page"]["filename"]
    if page_path is not None and not already_verified:
        verify_mhsp_file(page_path, manifest)

    if args.url:
        page_name = page_path.name if page_path is not None else manifest["page"]["filename"]
        run_live_check(args.url, page_name, manifest, prompt_text, args.also_chat)
    elif page_path is not None:
        pdir = page_path.parent
        print(
            "\nNext step: start tqserve (built with -DTQLLM_MONGRELKV=ON) and re-run with --url:\n"
            f"  tqserve --model <Qwen4-35B-A3B.gguf> --context 8192 --kv bf16 --reasoning off \\\n"
            f"    --enable-mongrel-kv-dir {pdir} --port 8086\n"
            f"  python3 tools/mongrelkv/check_qwen4_sample.py --page-dir {pdir} --url http://127.0.0.1:8086"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
