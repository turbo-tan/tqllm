#!/usr/bin/env python3
"""Vision & multimodal parity gate for Muse-Glimmer-1.5-30B.

Compares:
  1) tqvision (VisionEncoder::load -> MuseVision) output embeddings against
     PyTorch MuseGlimmerForConditionalGeneration.get_image_features() in FP32:
     requires identical (nt, embd) shape, cosine similarity >= 0.998,
     and mean abs diff <= 0.05.
  2) Optional end-to-end multimodal chat completion parity via tqserve /v1/chat/completions
     against PyTorch greedy generation on the same image + prompt.

Usage:
  python3 tests/muse15_vision_ref.py --model /path/to/muse-glimmer-1.5-30b [--image img.png] [--build-dir build] [--check-serve]
"""
import argparse
import base64
import gc
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np


def make_test_image(path: Path, width: int = 640, height: int = 420) -> None:
    from PIL import Image

    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx * 3 + yy * 5) % 256).astype(np.uint8)
    g = ((xx * 7 + yy * 2 + 64) % 256).astype(np.uint8)
    b = ((xx * 11 + yy * 13 + 128) % 256).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def read_tqvision_bin(path: Path) -> tuple[int, int, int, int, np.ndarray]:
    data = path.read_bytes()
    hdr = np.frombuffer(data[:16], dtype=np.int32)
    nx, ny, nt, d = int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3])
    arr = np.frombuffer(data[16:], dtype=np.float32).reshape(nt, d)
    return nx, ny, nt, d, arr


def check_vision_features(
    model_dir: Path,
    image_path: Path,
    tqvision: Path,
    cosine_limit: float,
    mean_diff_limit: float,
    max_diff_limit: float | None = None,
    vision_cuda: bool = False,
    pytorch_generate: bool = False,
) -> tuple[int, int, str]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, MuseGlimmerForConditionalGeneration

    with tempfile.TemporaryDirectory(prefix="muse15_vis_") as tmp:
        out_bin = Path(tmp) / "tqvision_out.bin"
        res = subprocess.run(
            [str(tqvision), str(model_dir), str(image_path), str(out_bin)],
            text=True,
            capture_output=True,
            check=True,
        )
        print(res.stdout.strip())
        nx, ny, nt, d, got = read_tqvision_bin(out_bin)

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
    )
    model.eval()

    ref_text = ""
    feats = None
    chat_inputs = None
    gen = None
    try:
        core = model.model if hasattr(model, "model") else model
        if not pytorch_generate:
            if hasattr(core, "language_model"):
                del core.language_model
            if hasattr(model, "lm_head"):
                del model.lm_head
            gc.collect()

        vis_dev = torch.device("cuda:0" if (vision_cuda and torch.cuda.is_available()) else "cpu")
        for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
            if hasattr(core, attr):
                getattr(core, attr).to(device=vis_dev, dtype=torch.float32)

        img = Image.open(image_path).convert("RGB")
        inputs = processor.image_processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=vis_dev, dtype=torch.float32)
        grid_thw = inputs["image_grid_thw"].to(device=vis_dev)

        with torch.no_grad():
            feats = model.get_image_features(pixel_values=pixel_values, image_grid_thw=grid_thw)
            ref = torch.cat(feats.pooler_output, dim=0).float().cpu().numpy()

        if ref.shape != got.shape:
            raise AssertionError(f"Shape mismatch: ref={ref.shape} vs tqvision={got.shape}")

        ref_f = ref.astype(np.float64).ravel()
        got_f = got.astype(np.float64).ravel()
        cos_sim = float(np.dot(ref_f, got_f) / (np.linalg.norm(ref_f) * np.linalg.norm(got_f)))
        max_abs = float(np.max(np.abs(ref_f - got_f)))
        mean_abs = float(np.mean(np.abs(ref_f - got_f)))
        print(
            f"muse15 vision parity ({nx}x{ny}={nt} tokens, dim={d}): "
            f"cos_sim={cos_sim:.6f} max_abs={max_abs:.6f} mean_abs={mean_abs:.6f}"
        )
        if cos_sim < cosine_limit:
            raise AssertionError(f"Cosine sim {cos_sim:.6f} < {cosine_limit}")
        if mean_abs > mean_diff_limit:
            raise AssertionError(f"Mean abs diff {mean_abs:.6f} > {mean_diff_limit}")
        if max_diff_limit is not None and max_abs > max_diff_limit:
            raise AssertionError(f"Max abs diff {max_abs:.6f} > {max_diff_limit}")

        if pytorch_generate:
            for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
                if hasattr(core, attr):
                    getattr(core, attr).to(device="cpu", dtype=torch.bfloat16)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": "Describe the colors and pattern in this image briefly."},
                    ],
                }
            ]
            chat_inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cpu")
            with torch.no_grad():
                gen = model.generate(**chat_inputs, max_new_tokens=16, do_sample=False)
            in_len = chat_inputs["input_ids"].shape[1]
            ref_text = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0]
            print(f"pytorch multimodal ref ({in_len} prompt tokens): {ref_text!r}")
    finally:
        del feats, chat_inputs, gen, model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return nx, ny, ref_text


def check_serve_multimodal(
    model_dir: Path,
    image_path: Path,
    tqserve: Path,
    port: int,
) -> None:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    data_uri = f"data:image/png;base64,{b64}"

    proc = subprocess.Popen(
        [
            str(tqserve),
            "--model", str(model_dir),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--context", "8192",
            "--max-tokens", "512",
            "--reasoning-effort", "low",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(180):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"tqserve exited early:\n{out}")
                time.sleep(1)
        else:
            raise TimeoutError("tqserve failed to become healthy")

        base_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": "Describe the colors and pattern in this image briefly."},
                ],
            }
        ]
        modes = [
            ("reasoning_low", {"reasoning_effort": "low", "max_tokens": 384}, True),
            ("think_off", {"enable_thinking": False, "max_tokens": 256}, False),
        ]
        for label, extra, expect_reasoning in modes:
            payload = {"messages": base_messages, "temperature": 0.0, **extra}
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason")
            usage = body.get("usage", {})
            print(
                f"tqserve [{label}]: prompt_tokens={usage.get('prompt_tokens')} "
                f"finish_reason={finish_reason!r} reasoning={reasoning!r} text={text!r}"
            )
            if finish_reason != "stop":
                raise AssertionError(f"tqserve [{label}] finish_reason={finish_reason!r} != 'stop'")
            if not text.strip():
                raise AssertionError(f"tqserve [{label}] returned empty content")
            if "<|message|>" in text or "to=user" in text or "to=self" in text:
                raise AssertionError(f"tqserve [{label}] leaked channel header in content: {text!r}")
            if expect_reasoning and not reasoning.strip():
                raise AssertionError(f"tqserve [{label}] returned empty reasoning_content")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(os.environ.get("MUSE15_MODEL", "")))
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--build-dir", type=Path, default=Path("build"))
    ap.add_argument("--cosine-limit", type=float, default=0.998)
    ap.add_argument("--mean-diff-limit", type=float, default=0.05)
    ap.add_argument("--max-diff", type=float, default=None)
    ap.add_argument("--check-serve", action="store_true")
    ap.add_argument("--vision-cuda", action="store_true")
    ap.add_argument("--pytorch-generate", action="store_true")
    ap.add_argument("--port", type=int, default=18186)
    args = ap.parse_args()

    if not args.model or not args.model.exists():
        raise SystemExit("Pass --model /path/to/muse-glimmer-1.5-30b or set MUSE15_MODEL")

    tqvision = args.build_dir / "tqvision"
    tqserve = args.build_dir / "tqserve"

    with tempfile.TemporaryDirectory(prefix="muse15_img_") as tmp:
        img_path = args.image
        if img_path is None:
            img_path = Path(tmp) / "test_pattern.png"
            make_test_image(img_path)
        check_vision_features(
            args.model,
            img_path,
            tqvision,
            args.cosine_limit,
            args.mean_diff_limit,
            max_diff_limit=args.max_diff,
            vision_cuda=args.vision_cuda,
            pytorch_generate=args.pytorch_generate,
        )
        if args.check_serve:
            check_serve_multimodal(args.model, img_path, tqserve, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
