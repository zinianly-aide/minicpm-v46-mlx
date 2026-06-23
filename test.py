#!/usr/bin/env python3
"""MiniCPM-V 4.6 MLX local vision smoke test.

Loads mlx-community/MiniCPM-V-4.6-mxfp4 (quantized MLX model), reads ./test.jpg,
and asks the model to describe the image and all visible text.
"""
import os
import sys
import time
import resource
from pathlib import Path

import psutil
from mlx_vlm import load, stream_generate, apply_chat_template

MODEL_ID = os.environ.get("MODEL_ID", "mlx-community/MiniCPM-V-4.6-mxfp4")
IMAGE_PATH = Path(os.environ.get("IMAGE_PATH", "test.jpg"))
PROMPT = os.environ.get("PROMPT", "请详细描述图片内容，并识别所有可见文字")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def peak_rss_gb() -> float:
    # macOS ru_maxrss is bytes; Linux is KiB. This deployment target is macOS.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return value / (1024 ** 3)
    return value / (1024 ** 2)


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Missing image: {IMAGE_PATH.resolve()}")

    print(f"Model: {MODEL_ID}")
    print(f"Image: {IMAGE_PATH.resolve()}")
    print(f"Prompt: {PROMPT}")

    t0 = time.perf_counter()
    model, processor = load(MODEL_ID)
    t_loaded = time.perf_counter()
    print(f"Load time: {t_loaded - t0:.2f}s | RSS after load: {rss_gb():.2f} GB")

    # Use mlx-vlm's wrapper so model-specific chat templates and image placeholders are correct.
    prompt = apply_chat_template(
        processor,
        getattr(model, "config", {}),
        PROMPT,
        num_images=1,
        add_generation_prompt=True,
    )

    t_gen0 = time.perf_counter()
    first_token_time = None
    result = None
    text_parts = []
    # stream_generate yields GenerationResult chunks; chunk.text may be incremental text.
    for chunk in stream_generate(
        model,
        processor,
        prompt=prompt,
        image=str(IMAGE_PATH),
        max_tokens=MAX_TOKENS,
    ):
        if first_token_time is None:
            first_token_time = time.perf_counter() - t_gen0
        piece = getattr(chunk, "text", "") or ""
        if piece:
            text_parts.append(piece)
        result = chunk
    t_done = time.perf_counter()

    if result is None:
        raise RuntimeError("No generation result returned")
    text = "".join(text_parts).strip() or getattr(result, "text", str(result))
    print("\n===== MODEL OUTPUT =====")
    print(text.strip())
    print("===== END OUTPUT =====\n")

    # mlx-vlm GenerationResult reports throughput and peak unified memory seen by MLX.
    prompt_tps = getattr(result, "prompt_tps", 0.0)
    gen_tps = getattr(result, "generation_tps", 0.0)
    prompt_tokens = getattr(result, "prompt_tokens", 0)
    generation_tokens = getattr(result, "generation_tokens", 0)
    mlx_peak = getattr(result, "peak_memory", 0.0)

    print("===== PERFORMANCE =====")
    print(f"First token time: {(first_token_time or 0.0):.3f}s")
    print(f"Generation wall time: {t_done - t_gen0:.2f}s")
    print(f"Total wall time incl. load: {t_done - t0:.2f}s")
    print(f"Prompt tokens: {prompt_tokens}")
    print(f"Generation tokens: {generation_tokens}")
    print(f"Prompt throughput: {prompt_tps:.2f} tok/s")
    print(f"Generation throughput: {gen_tps:.2f} tok/s")
    print(f"MLX peak memory: {mlx_peak:.2f} GB")
    print(f"Process RSS current: {rss_gb():.2f} GB")
    print(f"Process peak RSS: {peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
