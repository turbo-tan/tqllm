"""Opt-in end-to-end FITQ regression using the released checkpoint."""

import base64
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib


def request(port, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def chat_messages(port, messages, max_tokens):
    reply = request(port, "/v1/chat/completions", {
        "messages": messages, "temperature": 0,
        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
    })
    return reply["choices"][0]["message"]["content"], reply["usage"]["prompt_tokens"], reply.get("timings", {})


def chat(port, prompt, max_tokens):
    return chat_messages(port, [{"role": "user", "content": prompt}], max_tokens)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_args(server, model, *, np=1, mtp=False, prompt_cache=False, extra=()):
    port = free_port()
    args = [server, "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--context", "4096", "--np", str(np)]
    if not prompt_cache:
        args.extend(["--prompt-cache", "off"])
    if mtp:
        args.append("--mtp")
    args.extend(extra)
    return args, port


def reject_unsupported(server, model):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wrapped = tmp / "wrapped.tqfn"
        wrapped.write_text(f"gguf={model}\ndrafts=0\n")
        wrapped_mtp = tmp / "wrapped_mtp.tqfn"
        wrapped_mtp.write_text(f"gguf={model}\nmtp={tmp / 'missing-mtp.gguf'}\n")
        wrapped_hot = tmp / "wrapped_hot.tqfn"
        wrapped_hot.write_text(f"gguf={model}\ndrafts=0\nhot_map={tmp / 'missing-hot.bin'}\n")
        common_cli = (
            ({"extra": ("--self-spec", "--exact", "off")}, "FITQ does not support external drafters or --self-spec yet"),
            ({"np": 2, "mtp": True, "extra": ("--exact", "off")}, "FITQ requires one slot (--np 1)"),
            ({"extra": ("--split", "experts", "--tp-rank", "0", "--tp-world", "2", "--exact", "off")}, "FITQ does not support --split experts yet"),
            ({"extra": ("--split", "layer", "--tp-rank", "0", "--tp-world", "3", "--exact", "off")}, "FITQ --split layer requires two GPUs (--tp-world 2)"),
            ({"np": 2, "extra": ("--split", "layer", "--tp-rank", "0", "--tp-world", "2", "--exact", "off")}, "FITQ requires one slot (--np 1)"),
        )
        cases = [
            (server_args(server, src, **kw)[0], msg)
            for src in (model, wrapped) for kw, msg in common_cli
        ] + [
            (server_args(server, model, extra=("--model-draft", str(tmp / "missing-draft.gguf"), "--exact", "off"))[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, model, np=2, extra=("--exact", "off"))[0],
             "FITQ requires one slot (--np 1)"),
            (server_args(server, wrapped_mtp)[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, wrapped_hot)[0],
             "FITQ does not support hot/cold expert manifests or loop adapters"),
            (server_args(server, model, extra=("--loop-adapter", str(tmp / "missing-loop.json")))[0],
             "FITQ does not support hot/cold expert manifests or loop adapters"),
        ]
        for args, message in cases:
            try:
                result = subprocess.run(args, timeout=120,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            except subprocess.TimeoutExpired as error:
                raise AssertionError(f"tqserve did not refuse unsupported FITQ option at load:\n{error.stdout!r}") from error
            assert result.returncode != 0 and message in result.stdout, result.stdout
            print(f"rejected ({Path(args[2]).name}): {message}")


def full_banks_from_trace(trace, fit):
    ready = re.search(r"Flash-Next ready:\s+\d+\s+layers,\s+(\d+)\s+experts", trace)
    slots = re.search(r"(\d+)\s+expert slots/layer", fit)
    if not ready or not slots:
        return None
    return int(slots.group(1)) >= int(ready.group(1))


def resolve_draft_vocab(tmp):
    vocab = os.environ.get("FITQ_DRAFT_VOCAB")
    if vocab:
        return vocab
    vocab_file = tmp / "draft_vocab_16k.txt"
    vocab_file.write_text("llama-mtp-vocab-v1 248320 16384\n" + "\n".join(str(i) for i in range(16384)) + "\n")
    return str(vocab_file)


def visible_gpus():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        return [g.strip() for g in vis.split(",") if g.strip() and g.strip() != "-1"]
    res = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if res.returncode != 0:
        return []
    return [str(i) for i, line in enumerate(res.stdout.splitlines()) if line.startswith("GPU ")]


def stop_procs(procs):
    for proc in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
    for proc in procs:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def wait_health(port, procs, label="FITQ"):
    deadline = time.monotonic() + 300
    while True:
        try:
            return request(port, "/health", timeout=2)
        except (OSError, urllib.error.URLError):
            if any(p.poll() is not None for p in procs) or time.monotonic() >= deadline:
                raise RuntimeError(f"{label} server did not reach /health")
            time.sleep(0.25)


def probe_server(port, procs, *, label, mtp=False, long_prompt=False, repeat_hello=False, distinct_second=False, prompt_cache=False):
    try:
        health = wait_health(port, procs, label)
        assert health["status"] == "ok" and health["context"] == 4096 and "FITQ" in health["fit"], health
        if mtp:
            assert "MTP" in health["fit"], health
        text, _, timings = chat(port, "Say hello.", 64)
        assert text and "hello" in text.lower(), f"{label} hello was incoherent: {text!r}"
        if mtp:
            draft_n = timings.get("draft_n", 0)
            draft_acc = timings.get("draft_n_accepted", 0)
            assert draft_n > 0 and draft_acc > 0, f"{label} MTP did not accept drafts: {timings!r}"
            print(f"{label} MTP hello drafts: {draft_acc}/{draft_n} accepted")
        turn2 = None
        if prompt_cache:
            text_repeat, _, _ = chat(port, "Say hello.", 64)
            assert text_repeat == text, f"{label} prompt-cache repeat hello differs: {text_repeat!r} vs {text!r}"
            turn2, _, _ = chat_messages(port, [
                {"role": "user", "content": "Say hello."},
                {"role": "assistant", "content": text},
                {"role": "user", "content": "What is 6 * 7? Answer with the number only."},
            ], 16)
            assert turn2 and "42" in turn2, f"{label} prompt-cache turn 2 wrong: {turn2!r}"
        if repeat_hello:
            text2, _, timings2 = chat(port, "Say hello.", 64)
            assert text2 == text, f"{label} repeat hello differs: {text2!r} vs {text!r}"
            if mtp:
                assert timings2.get("draft_n", 0) > 0 and timings2.get("draft_n_accepted", 0) > 0, timings2
        if distinct_second:
            # Distinct short prompt cannot hit copy_history_, proving kept MTP graphs are reused across requests.
            seq_text, _, seq_timings = chat(port, "Count from 1 to 5 separated by spaces.", 32)
            assert seq_text and "1" in seq_text and "5" in seq_text, f"{label} distinct second prompt wrong: {seq_text!r}"
            if mtp:
                assert seq_timings.get("draft_n", 0) > 0 and seq_timings.get("draft_n_accepted", 0) > 0, seq_timings
        long_answer = None
        if long_prompt:
            prompt = " Paris is the capital of France." * 565
            prompt += "\nWhat is the capital of France? Answer with the city name only."
            answer, tokens, long_timings = chat(port, prompt, 16)
            assert 3900 <= tokens < 4096, f"expected a near-4K prompt, got {tokens} tokens"
            assert answer and "paris" in answer.lower(), (tokens, answer)
            long_answer = answer
            print(f"{label} {tokens}-token prompt: {answer!r} (drafts {long_timings.get('draft_n_accepted', 0)}/{long_timings.get('draft_n', 0)})")
        return health, text, long_answer, turn2
    finally:
        stop_procs(procs)


def run(server, model, log, *, graphs, long_prompt=False, arena_mb=None, mtp=False, draft_vocab=None, repeat_hello=False, prompt_cache=False):
    extra = ("--draft-vocab", str(draft_vocab)) if draft_vocab else ()
    args, port = server_args(server, model, mtp=mtp, prompt_cache=prompt_cache, extra=extra)
    env = dict(os.environ, TQLLM_DEBUG="graphs" if graphs else "graphs:eager")
    if arena_mb is not None:
        env["TQFN_ARENA_MB"] = str(arena_mb)
    else:
        env.pop("TQFN_ARENA_MB", None)
    with log.open("w") as out, subprocess.Popen(args, env=env, stdout=out, stderr=out) as proc:
        health, text, long_answer, turn2 = probe_server(
            port, [proc], label="FITQ", mtp=mtp, long_prompt=long_prompt,
            repeat_hello=repeat_hello, prompt_cache=prompt_cache,
        )
    trace = log.read_text()
    full_banks = full_banks_from_trace(trace, health["fit"])
    if not graphs:
        assert "captured static full-step graph" not in trace, trace
        if mtp:
            assert "captured MTP step graph" not in trace, trace
    elif full_banks:
        if arena_mb is not None:
            # a capture that allocates outside the arena is thrown away and the step runs eager (GraphRunner, #392)
            assert "CUDA graph disabled after capture error: buffers outside the arena" in trace, trace
            assert "captured static full-step graph" not in trace, trace
        else:
            assert "captured static full-step graph" in trace, trace
            assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace), trace
            if mtp:
                assert re.search(r"captured MTP step graph [^\n]*\(kept,", trace), trace
                if repeat_hello:
                    assert len(re.findall(r"captured MTP step graph [^\n]*bucket=1024 [^\n]*\(kept, total 1\)", trace)) == 1, trace
    return text, long_answer, full_banks, turn2


def run_split(server, model, log0, log1, gpus, *, mtp=False, draft_vocab=None, long_prompt=False,
              distinct_second=False, prompt_cache=False, prefill_chunk=None):
    tp_port = free_port()
    common_extra = ("--split", "layer", "--tp-world", "2", "--tp-port", str(tp_port))
    if draft_vocab:
        common_extra += ("--draft-vocab", str(draft_vocab))
    if prefill_chunk is not None:
        common_extra += ("--prefill-chunk", str(prefill_chunk))
    args0, port = server_args(server, model, mtp=mtp, prompt_cache=prompt_cache, extra=common_extra + ("--tp-rank", "0"))
    args1, _ = server_args(server, model, mtp=mtp, prompt_cache=prompt_cache,
                           extra=common_extra + ("--tp-rank", "1", "--tp-peer", "127.0.0.1"))
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0], TQLLM_DEBUG="graphs")
    env1 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[1], TQLLM_DEBUG="graphs")
    env0.pop("TQFN_ARENA_MB", None)
    env1.pop("TQFN_ARENA_MB", None)
    with log0.open("w") as out0, log1.open("w") as out1, \
         subprocess.Popen(args1, env=env1, stdout=out1, stderr=out1) as proc1, \
         subprocess.Popen(args0, env=env0, stdout=out0, stderr=out0) as proc0:
        _, text, long_answer, turn2 = probe_server(
            port, [proc0, proc1], label="FITQ --split layer", mtp=mtp, long_prompt=long_prompt,
            distinct_second=distinct_second, prompt_cache=prompt_cache,
        )
    trace0, trace1 = log0.read_text(), log1.read_text()
    assert "--split layer rank 0 of 2" in trace0 and "--split layer rank 1 of 2" in trace1, (trace0, trace1)
    if mtp:
        assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace0), trace0
        assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace1), trace1
        assert re.search(r"captured MTP step graph [^\n]*\(kept,", trace1), trace1
        if distinct_second:
            assert len(re.findall(r"captured MTP step graph [^\n]*bucket=1024 [^\n]*\(kept, total 1\)", trace1)) == 1, trace1
    return text, long_answer, turn2


def make_test_png(top=(220, 30, 30), bottom=(30, 60, 220)):
    w, h = 128, 128
    raw = (b"\x00" + bytes(top) * w) * (h // 2) + (b"\x00" + bytes(bottom) * w) * (h // 2)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def chat_vision(port, png_bytes, prompt, max_tokens=24):
    url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": prompt},
    ]}]
    return chat_messages(port, messages, max_tokens)


def run_vision(server, model, log0, log1=None, gpus=None, *, prompt_cache=False):
    png1 = make_test_png((220, 30, 30), (30, 60, 220))
    png2 = make_test_png((30, 200, 50), (240, 210, 30))
    vis_prompt = "Name the two main colors in this image in one short sentence."
    if log1 is not None:
        tp_port = free_port()
        common = ("--split", "layer", "--tp-world", "2", "--tp-port", str(tp_port))
        args0, port = server_args(server, model, mtp=True, prompt_cache=prompt_cache,
                                  extra=common + ("--tp-rank", "0", "--mmproj", str(model)))
        args1, _ = server_args(server, model, mtp=True, prompt_cache=prompt_cache,
                               extra=common + ("--tp-rank", "1", "--tp-peer", "127.0.0.1"))
        specs = [(args1, log1, gpus[1]), (args0, log0, gpus[0])]
    else:
        args, port = server_args(server, model, mtp=True, prompt_cache=prompt_cache, extra=("--mmproj", str(model)))
        specs = [(args, log0, None)]
    with contextlib.ExitStack() as stack:
        procs = []
        for args, log, gpu in specs:
            env = dict(os.environ, TQLLM_DEBUG="graphs")
            env.pop("TQFN_ARENA_MB", None)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            out = stack.enter_context(log.open("w"))
            procs.append(stack.enter_context(subprocess.Popen(args, env=env, stdout=out, stderr=out)))
        try:
            health = wait_health(port, procs)
            vis_text, vis_toks, vis_timings = chat_vision(port, png1, vis_prompt)
            vis_text2 = None
            if prompt_cache:
                # Second distinct image of the same grid verifies prompt-cache key separation and M-RoPE re-attach.
                vis_text2, _, _ = chat_vision(port, png2, vis_prompt)
            txt_text, _, _ = chat(port, "Say hello.", 16)
        finally:
            stop_procs(procs)
    trace0 = log0.read_text()
    trace1 = log1.read_text() if log1 is not None else trace0
    assert "vision encoder" in trace0 and "image prompt:" in trace0, trace0
    for tr in (trace0, trace1):
        assert "position past its M-RoPE table" not in tr, tr
        assert "graph capture failed" not in tr, tr
    if full_banks_from_trace(trace0, health["fit"]):
        assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace0), trace0
        assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace1), trace1
        assert re.search(r"captured MTP step graph [^\n]*\(kept,", trace1), trace1
    assert vis_timings.get("draft_n", 0) > 0, vis_timings
    return vis_text, txt_text, vis_toks, vis_text2


def main():
    model = os.environ.get("FITQ_MODEL_DIR")
    if not model:
        print("FITQ_MODEL_DIR is unset; skipping live FITQ inference")
        return 77
    if sys.argv[2:] == ["--reject-mtp"]:
        reject_unsupported(sys.argv[1], model)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            if sys.argv[2:] == ["--vision"]:
                vis1, txt1, toks1, vis1_b = run_vision(sys.argv[1], model, tmp / "server-vis-1gpu.log", prompt_cache=True)
                assert vis1 and "red" in vis1.lower() and "blue" in vis1.lower(), f"unexpected 1-GPU FITQ vision answer: {vis1!r}"
                assert vis1_b and "green" in vis1_b.lower() and "yellow" in vis1_b.lower(), f"unexpected 1-GPU 2nd image answer: {vis1_b!r}"
                assert txt1, "empty text follow-up after 1-GPU vision request"
                print(f"FITQ 1-GPU native vision ({toks1} prompt tok): {vis1!r} | img2: {vis1_b!r} | follow-up: {txt1!r}")
                gpus = visible_gpus()
                if len(gpus) >= 2:
                    vis2, txt2, toks2, vis2_b = run_vision(sys.argv[1], model, tmp / "server-vis-split-r0.log",
                                                           tmp / "server-vis-split-r1.log", gpus, prompt_cache=True)
                    assert toks2 == toks1 and vis2 == vis1 and vis2_b == vis1_b, (
                        f"FITQ 2-GPU vision differs from 1-GPU: {(vis2, vis2_b)!r} vs {(vis1, vis1_b)!r}"
                    )
                    assert txt2 == txt1, f"FITQ 2-GPU post-vision text differs from 1-GPU: {txt2!r} vs {txt1!r}"
                    print(f"FITQ 2-GPU --split layer native vision (2 images + prompt-cache + kept graphs) matches 1-GPU byte-for-byte: {vis2!r}")
            elif sys.argv[2:] == ["--split-layer"]:
                gpus = visible_gpus()
                if len(gpus) < 2:
                    print("Fewer than 2 visible GPUs; skipping 2-GPU FITQ --split layer test")
                    return 77
                plain = run(sys.argv[1], model, tmp / "server-1gpu.log", graphs=True, long_prompt=True, prompt_cache=True)
                sp_plain = run_split(sys.argv[1], model, tmp / "server-split-r0.log", tmp / "server-split-r1.log",
                                     gpus, long_prompt=True, prefill_chunk=2048)
                assert sp_plain[:2] == plain[:2], f"FITQ --split layer plain differs from 1-GPU: {sp_plain[:2]!r} vs {plain[:2]!r}"
                vocab = resolve_draft_vocab(tmp)
                sp_mtp = run_split(sys.argv[1], model, tmp / "server-split-mtp-r0.log", tmp / "server-split-mtp-r1.log",
                                   gpus, mtp=True, draft_vocab=vocab, long_prompt=True, distinct_second=True,
                                   prompt_cache=True, prefill_chunk=2048)
                assert sp_mtp[:2] == plain[:2], f"FITQ --split layer --mtp differs from 1-GPU: {sp_mtp[:2]!r} vs {plain[:2]!r}"
                assert sp_mtp[2] == plain[3], f"FITQ --split layer prompt-cache turn 2 differs: {sp_mtp[2]!r} vs {plain[3]!r}"
                print(f"FITQ --split layer (plain + --mtp --draft-vocab, multi-chunk, prompt-cache, kept MTP graphs) matches 1-GPU byte-for-byte: {sp_mtp[0]!r}")
            elif sys.argv[2:] == ["--mtp"]:
                plain = run(sys.argv[1], model, tmp / "server-plain.log", graphs=True, long_prompt=True)
                mtp = run(sys.argv[1], model, tmp / "server-mtp.log", graphs=True, long_prompt=True, mtp=True, repeat_hello=True)
                mtp_eager = run(sys.argv[1], model, tmp / "server-mtp-eager.log", graphs=False, mtp=True, prompt_cache=True)
                assert plain[:2] == mtp[:2], f"FITQ --mtp greedy text differs from plain: plain={plain[:2]!r} mtp={mtp[:2]!r}"
                assert mtp_eager[0] == plain[0], f"FITQ --mtp eager differs from plain: {mtp_eager[0]!r} vs {plain[0]!r}"
                vocab = resolve_draft_vocab(tmp)
                mtp_cli_dv = run(sys.argv[1], model, tmp / "server-mtp-cli-dv.log", graphs=True, mtp=True,
                                 draft_vocab=vocab, prompt_cache=True)
                assert mtp_cli_dv[0] == plain[0], f"FITQ --mtp --draft-vocab differs from plain: {mtp_cli_dv[0]!r} vs {plain[0]!r}"
                assert mtp_cli_dv[3] == mtp_eager[3], (
                    f"FITQ --mtp prompt-cache turn 2 differs from eager: {mtp_cli_dv[3]!r} vs {mtp_eager[3]!r}"
                )
                wrapped = tmp / "fitq_mtp.tqfn"
                wrapped.write_text(f"gguf={Path(model).resolve()}\ndraft_vocab={Path(vocab).resolve()}\n")
                mtp_dv = run(sys.argv[1], wrapped, tmp / "server-mtp-dv.log", graphs=True, mtp=True)
                assert mtp_dv[0] == plain[0], f"FITQ --mtp + .tqfn draft_vocab differs from plain: {mtp_dv[0]!r} vs {plain[0]!r}"
                print(f"FITQ --mtp (graphed, eager, CLI --draft-vocab + prompt-cache ON, .tqfn) matches plain byte-for-byte: {mtp[0]!r}")
            else:
                file, = Path(model).glob("*.fitq")
                sources = ((model, True, None), (model, False, None), (file, True, None))
                results = [run(sys.argv[1], source, tmp / f"server-{i}.log", graphs=graphs,
                               long_prompt=i == 0, arena_mb=arena_mb)
                           for i, (source, graphs, arena_mb) in enumerate(sources)]
                answers = [r[0] for r in results]
                assert answers[0] == answers[1] == answers[2], f"FITQ greedy graph/eager text differs: {answers!r}"
                pc_graph = run(sys.argv[1], model, tmp / "server-pc.log", graphs=True, prompt_cache=True)
                pc_eager = run(sys.argv[1], model, tmp / "server-pc-eager.log", graphs=False, prompt_cache=True)
                assert pc_graph[0] == answers[0] and pc_eager[0] == answers[0], "FITQ prompt-cache hello differs"
                assert pc_graph[3] == pc_eager[3], f"FITQ prompt-cache turn 2 differs: {pc_graph[3]!r} vs {pc_eager[3]!r}"
                print(f"FITQ default prompt-cache ON 2-turn matches eager: {pc_graph[3]!r}")
                if results[0][2]:
                    spilled, _, spill_full, _ = run(sys.argv[1], model, tmp / "server-arena.log", graphs=True, arena_mb=1, mtp=True)  # 1 MB holds a plain step, not one with drafts (0: default size)
                    assert spilled == answers[1], f"FITQ constrained-arena text differs from eager: {spilled!r} vs {answers[1]!r}"
                    # the MTP bank can leave room for fewer experts than the plain server had: then nothing is captured or rejected
                    print("FITQ constrained-arena capture spill rejected and greedy tokens match eager" if spill_full else
                          "FITQ constrained-arena greedy tokens match eager; capture spill NOT CHECKED (partial expert banks with MTP)")
                print(f"FITQ hello is byte-identical across fresh servers: {answers[0]!r}")
        except Exception:
            for log in sorted(tmp.glob("server-*.log")):
                print(log.read_text(), file=sys.stderr)
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
