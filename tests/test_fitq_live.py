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


def server_args(server, model, *, np=1, mtp=False, prompt_cache=False, extra=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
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
        dummy_vocab = tmp / "draft_vocab.txt"
        dummy_vocab.write_text("llama-mtp-vocab-v1 248320 1\n0\n")
        wrapped = tmp / "wrapped.tqfn"
        wrapped.write_text(f"gguf={model}\ndrafts=0\n")
        wrapped_dv = tmp / "wrapped_dv.tqfn"
        wrapped_dv.write_text(f"gguf={model}\ndrafts=0\ndraft_vocab={dummy_vocab}\n")
        wrapped_mtp = tmp / "wrapped_mtp.tqfn"
        wrapped_mtp.write_text(f"gguf={model}\nmtp={tmp / 'missing-mtp.gguf'}\n")
        wrapped_hot = tmp / "wrapped_hot.tqfn"
        wrapped_hot.write_text(f"gguf={model}\ndrafts=0\nhot_map={tmp / 'missing-hot.bin'}\n")
        cases = (
            (server_args(server, model, mtp=True)[0],
             "FITQ --mtp is not supported yet"),
            (server_args(server, model, extra=("--draft-vocab", str(dummy_vocab)))[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, model, extra=("--self-spec", "--exact", "off"))[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, model, np=2, extra=("--exact", "off"))[0],
             "FITQ requires one slot on one GPU"),
            (server_args(server, model, extra=("--split", "layer", "--tp-rank", "0", "--tp-world", "2", "--exact", "off"))[0],
             "FITQ requires one GPU"),
            (server_args(server, model, extra=("--mmproj", str(tmp / "mmproj.gguf")))[0],
             "FITQ serves text only; --mmproj is not supported"),
            (server_args(server, wrapped, mtp=True)[0],
             "FITQ --mtp is not supported yet"),
            (server_args(server, wrapped, extra=("--draft-vocab", str(dummy_vocab)))[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, wrapped, extra=("--self-spec", "--exact", "off"))[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, wrapped, np=2, extra=("--exact", "off"))[0],
             "FITQ requires one slot on one GPU"),
            (server_args(server, wrapped, extra=("--split", "layer", "--tp-rank", "0", "--tp-world", "2", "--exact", "off"))[0],
             "FITQ requires one GPU"),
            (server_args(server, wrapped, extra=("--mmproj", str(tmp / "mmproj.gguf")))[0],
             "FITQ serves text only; --mmproj is not supported"),
            (server_args(server, wrapped_dv)[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, wrapped_mtp)[0],
             "FITQ does not support external drafters or --self-spec yet"),
            (server_args(server, wrapped_hot)[0],
             "FITQ does not support hot/cold expert manifests or loop adapters"),
            (server_args(server, model, extra=("--loop-adapter", str(tmp / "missing-loop.json")))[0],
             "FITQ does not support hot/cold expert manifests or loop adapters"),
        )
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


def run(server, model, log, *, graphs, long_prompt=False, arena_mb=None, prompt_cache=False):
    args, port = server_args(server, model, prompt_cache=prompt_cache)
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
            text, _, _ = chat(port, "Say hello.", 64)
            assert text and "hello" in text.lower(), f"FITQ hello was incoherent: {text!r}"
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
            long_answer = None
            if long_prompt:
                prompt = " Paris is the capital of France." * 565
                prompt += "\nWhat is the capital of France? Answer with the city name only."
                answer, tokens, _ = chat(port, prompt, 16)
                assert 3900 <= tokens < 4096, f"expected a near-4K prompt, got {tokens} tokens"
                assert answer and "paris" in answer.lower(), (tokens, answer)
                long_answer = answer
                print(f"FITQ {tokens}-token prompt: {answer!r}")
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
    elif full_banks:
        assert "captured static full-step graph" in trace, trace
        if arena_mb is not None:
            assert "not kept: buffers outside the arena" in trace, trace
        else:
            assert "(kept," in trace, trace
    return text, long_answer, full_banks, turn2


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
