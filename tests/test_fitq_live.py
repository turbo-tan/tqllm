"""Opt-in end-to-end FITQ regression using the released checkpoint."""

import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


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
            ({"extra": ("--mmproj", str(tmp / "mmproj.gguf"))}, "FITQ serves text only; --mmproj is not supported"),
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


def run(server, model, log, *, graphs, long_prompt=False, arena_mb=None, mtp=False, draft_vocab=None, repeat_hello=False, prompt_cache=False):
    extra = ("--draft-vocab", str(draft_vocab)) if draft_vocab else ()
    args, port = server_args(server, model, mtp=mtp, prompt_cache=prompt_cache, extra=extra)
    env = dict(os.environ, TQLLM_DEBUG="graphs" if graphs else "graphs:eager")
    if arena_mb is not None:
        env["TQFN_ARENA_MB"] = str(arena_mb)
    else:
        env.pop("TQFN_ARENA_MB", None)
    with log.open("w") as out, subprocess.Popen(args, env=env, stdout=out, stderr=out) as proc:
        try:
            deadline = time.monotonic() + 300
            while True:
                try:
                    health = request(port, "/health", timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("FITQ server did not reach /health")
                    time.sleep(0.25)
            assert health["status"] == "ok" and health["context"] == 4096 and "FITQ" in health["fit"], health
            if mtp:
                assert "MTP" in health["fit"], health
            text, _, timings = chat(port, "Say hello.", 64)
            assert text and "hello" in text.lower(), f"FITQ hello was incoherent: {text!r}"
            if mtp:
                draft_n = timings.get("draft_n", 0)
                draft_acc = timings.get("draft_n_accepted", 0)
                assert draft_n > 0 and draft_acc > 0, f"FITQ MTP did not accept drafts: {timings!r}"
                print(f"FITQ MTP hello drafts: {draft_acc}/{draft_n} accepted")
            turn2 = None
            if prompt_cache:
                text_repeat, _, _ = chat(port, "Say hello.", 64)
                assert text_repeat == text, f"FITQ prompt-cache repeat hello differs: {text_repeat!r} vs {text!r}"
                turn2, _, _ = chat_messages(port, [
                    {"role": "user", "content": "Say hello."},
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "What is 6 * 7? Answer with the number only."},
                ], 16)
                assert turn2 and "42" in turn2, f"FITQ prompt-cache turn 2 wrong: {turn2!r}"
            if repeat_hello:
                text2, _, timings2 = chat(port, "Say hello.", 64)
                assert text2 == text, f"FITQ repeat hello differs: {text2!r} vs {text!r}"
                if mtp:
                    assert timings2.get("draft_n", 0) > 0 and timings2.get("draft_n_accepted", 0) > 0, timings2
            long_answer = None
            if long_prompt:
                prompt = " Paris is the capital of France." * 565
                prompt += "\nWhat is the capital of France? Answer with the city name only."
                answer, tokens, long_timings = chat(port, prompt, 16)
                assert 3900 <= tokens < 4096, f"expected a near-4K prompt, got {tokens} tokens"
                assert answer and "paris" in answer.lower(), (tokens, answer)
                long_answer = answer
                print(f"FITQ {tokens}-token prompt: {answer!r} (drafts {long_timings.get('draft_n_accepted', 0)}/{long_timings.get('draft_n', 0)})")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    trace = log.read_text()
    full_banks = full_banks_from_trace(trace, health["fit"])
    if not graphs:
        assert "captured static full-step graph" not in trace, trace
        if mtp:
            assert "captured MTP step graph" not in trace, trace
    elif full_banks:
        assert "captured static full-step graph" in trace, trace
        if mtp:
            assert "captured MTP step graph" in trace, trace
        if arena_mb is not None:
            assert "not kept: buffers outside the arena" in trace, trace
        else:
            assert re.search(r"captured static full-step graph [^\n]*\(kept,", trace), trace
            if mtp:
                assert re.search(r"captured MTP step graph [^\n]*\(kept,", trace), trace
                if repeat_hello:
                    assert len(re.findall(r"captured MTP step graph [^\n]*bucket=1024 [^\n]*\(kept, total 1\)", trace)) == 1, trace
    return text, long_answer, full_banks, turn2


def gpu_count():
    res = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if res.returncode != 0:
        return 0
    return sum(1 for line in res.stdout.splitlines() if line.startswith("GPU "))


def run_split(server, model, log0, log1, *, mtp=False, draft_vocab=None, long_prompt=False, repeat_hello=False):
    tp_port = free_port()
    common_extra = ("--split", "layer", "--tp-world", "2", "--tp-port", str(tp_port))
    if draft_vocab:
        common_extra += ("--draft-vocab", str(draft_vocab))
    args0, port = server_args(server, model, mtp=mtp, extra=common_extra + ("--tp-rank", "0"))
    args1, _ = server_args(server, model, mtp=mtp, extra=common_extra + ("--tp-rank", "1", "--tp-peer", "127.0.0.1"))
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TQLLM_DEBUG="graphs")
    env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1", TQLLM_DEBUG="graphs")
    env0.pop("TQFN_ARENA_MB", None)
    env1.pop("TQFN_ARENA_MB", None)
    with log0.open("w") as out0, log1.open("w") as out1, \
         subprocess.Popen(args1, env=env1, stdout=out1, stderr=out1) as proc1, \
         subprocess.Popen(args0, env=env0, stdout=out0, stderr=out0) as proc0:
        try:
            deadline = time.monotonic() + 300
            while True:
                try:
                    health = request(port, "/health", timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    if proc0.poll() is not None or proc1.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("FITQ --split layer server did not reach /health")
                    time.sleep(0.25)
            assert health["status"] == "ok" and health["context"] == 4096 and "FITQ" in health["fit"], health
            if mtp:
                assert "MTP" in health["fit"], health
            text, _, timings = chat(port, "Say hello.", 64)
            assert text and "hello" in text.lower(), f"FITQ split hello incoherent: {text!r}"
            if mtp:
                draft_n = timings.get("draft_n", 0)
                draft_acc = timings.get("draft_n_accepted", 0)
                assert draft_n > 0 and draft_acc > 0, f"FITQ split MTP did not accept drafts: {timings!r}"
                print(f"FITQ --split layer MTP hello drafts: {draft_acc}/{draft_n} accepted")
            if repeat_hello:
                text2, _, timings2 = chat(port, "Say hello.", 64)
                assert text2 == text, f"FITQ split repeat hello differs: {text2!r} vs {text!r}"
                if mtp:
                    assert timings2.get("draft_n", 0) > 0 and timings2.get("draft_n_accepted", 0) > 0, timings2
            long_answer = None
            if long_prompt:
                prompt = " Paris is the capital of France." * 565
                prompt += "\nWhat is the capital of France? Answer with the city name only."
                answer, tokens, long_timings = chat(port, prompt, 16)
                assert 3900 <= tokens < 4096, f"expected a near-4K prompt, got {tokens} tokens"
                assert answer and "paris" in answer.lower(), (tokens, answer)
                long_answer = answer
                print(f"FITQ --split layer {tokens}-token prompt: {answer!r} (drafts {long_timings.get('draft_n_accepted', 0)}/{long_timings.get('draft_n', 0)})")
        finally:
            for proc in (proc0, proc1):
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            for proc in (proc0, proc1):
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    trace0, trace1 = log0.read_text(), log1.read_text()
    assert "--split layer rank 0 of 2" in trace0 and "--split layer rank 1 of 2" in trace1, (trace0, trace1)
    if mtp:
        assert re.search(r"captured MTP step graph [^\n]*\(kept,", trace1), trace1
        if repeat_hello:
            assert len(re.findall(r"captured MTP step graph [^\n]*bucket=1024 [^\n]*\(kept, total 1\)", trace1)) == 1, trace1
    return text, long_answer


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
            if sys.argv[2:] == ["--split-layer"]:
                if gpu_count() < 2:
                    print("Fewer than 2 GPUs detected; skipping 2-GPU FITQ --split layer test")
                    return 77
                plain = run(sys.argv[1], model, tmp / "server-1gpu.log", graphs=True, long_prompt=True)
                sp_plain = run_split(sys.argv[1], model, tmp / "server-split-r0.log", tmp / "server-split-r1.log", long_prompt=True)
                assert sp_plain == plain[:2], f"FITQ --split layer plain differs from 1-GPU: {sp_plain!r} vs {plain[:2]!r}"
                vocab = os.environ.get("FITQ_DRAFT_VOCAB")
                if not vocab:
                    vocab_file = tmp / "draft_vocab_16k.txt"
                    vocab_file.write_text("llama-mtp-vocab-v1 248320 16384\n" + "\n".join(str(i) for i in range(16384)) + "\n")
                    vocab = str(vocab_file)
                sp_mtp = run_split(sys.argv[1], model, tmp / "server-split-mtp-r0.log", tmp / "server-split-mtp-r1.log",
                                   mtp=True, draft_vocab=vocab, long_prompt=True, repeat_hello=True)
                assert sp_mtp == plain[:2], f"FITQ --split layer --mtp differs from 1-GPU: {sp_mtp!r} vs {plain[:2]!r}"
                print(f"FITQ --split layer (plain + --mtp --draft-vocab) matches 1-GPU byte-for-byte: {sp_mtp[0]!r}")
            elif sys.argv[2:] == ["--mtp"]:
                plain = run(sys.argv[1], model, tmp / "server-plain.log", graphs=True, long_prompt=True)
                mtp = run(sys.argv[1], model, tmp / "server-mtp.log", graphs=True, long_prompt=True, mtp=True, repeat_hello=True)
                mtp_eager = run(sys.argv[1], model, tmp / "server-mtp-eager.log", graphs=False, mtp=True, prompt_cache=True)
                assert plain[:2] == mtp[:2], f"FITQ --mtp greedy text differs from plain: plain={plain[:2]!r} mtp={mtp[:2]!r}"
                assert mtp_eager[0] == plain[0], f"FITQ --mtp eager differs from plain: {mtp_eager[0]!r} vs {plain[0]!r}"
                vocab = os.environ.get("FITQ_DRAFT_VOCAB")
                if not vocab:
                    vocab_file = tmp / "draft_vocab_16k.txt"
                    vocab_file.write_text("llama-mtp-vocab-v1 248320 16384\n" + "\n".join(str(i) for i in range(16384)) + "\n")
                    vocab = str(vocab_file)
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
                    spilled, _, _, _ = run(sys.argv[1], model, tmp / "server-arena.log", graphs=True, arena_mb=1)
                    assert spilled == answers[1], f"FITQ constrained-arena text differs from eager: {spilled!r} vs {answers[1]!r}"
                    print("FITQ constrained-arena capture spill rejected and greedy tokens match eager")
                print(f"FITQ hello is byte-identical across fresh servers: {answers[0]!r}")
        except Exception:
            for log in sorted(tmp.glob("server-*.log")):
                print(log.read_text(), file=sys.stderr)
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
