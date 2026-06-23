#!/usr/bin/env python3
"""OpenAI-compatible Vision Chat API for MiniCPM-V 4.6 MLX.

Run:
  source venv/bin/activate
  uvicorn server:app --host 0.0.0.0 --port 8000
"""
import base64
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from mlx_vlm import load, generate, apply_chat_template

MODEL_ID = os.environ.get("MODEL_ID", "mlx-community/MiniCPM-V-4.6-mxfp4")
DEFAULT_MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))

app = FastAPI(title="MiniCPM-V 4.6 MLX OpenAI-compatible API")
_model = None
_processor = None


class ChatRequest(BaseModel):
    model: str = Field(default="minicpm-v46")
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    temperature: float | None = 0.0
    stream: bool | None = False


def get_model():
    global _model, _processor
    if _model is None or _processor is None:
        _model, _processor = load(MODEL_ID)
    return _model, _processor


def image_url_to_file(url: str) -> str:
    if url.startswith("data:image"):
        try:
            header, data = url.split(",", 1)
            suffix = ".png" if "png" in header.lower() else ".jpg"
            raw = base64.b64decode(data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image_url: {exc}")
        f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        f.write(raw)
        f.close()
        return f.name

    if url.startswith("http://") or url.startswith("https://"):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to download image_url: {exc}")
        content_type = r.headers.get("content-type", "").lower()
        suffix = ".png" if "png" in content_type else ".jpg"
        f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        f.write(r.content)
        f.close()
        return f.name

    # Local path support is useful for trusted local testing, although OpenAI only defines URL/data URL.
    p = Path(url).expanduser()
    if p.exists():
        return str(p)
    raise HTTPException(status_code=400, detail="image_url.url must be http(s), data:image/*;base64, or an existing local path")


def extract_user_payload(messages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    texts: list[str] = []
    images: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    texts.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    image_url = item.get("image_url") or {}
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    if url:
                        images.append(image_url_to_file(url))
    prompt = "\n".join(t for t in texts if t).strip() or "请描述图片内容"
    return prompt, images


@app.get("/health")
def health():
    return {"status": "ok", "model": "minicpm-v46", "backend": "mlx", "model_id": MODEL_ID}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "minicpm-v46",
                "object": "model",
                "created": 0,
                "owned_by": "local-mlx",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if req.stream:
        raise HTTPException(status_code=400, detail="stream=true is not implemented in this minimal server")
    prompt_text, images = extract_user_payload(req.messages)

    model, processor = get_model()
    prompt = apply_chat_template(
        processor,
        getattr(model, "config", {}),
        prompt_text,
        num_images=len(images),
        add_generation_prompt=True,
    )

    started = time.perf_counter()
    result = generate(
        model,
        processor,
        prompt=prompt,
        image=(images if len(images) > 1 else (images[0] if images else None)),
        max_tokens=req.max_tokens or DEFAULT_MAX_TOKENS,
        temperature=req.temperature if req.temperature is not None else 0.0,
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    text = getattr(result, "text", str(result)).strip()

    prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(result, "generation_tokens", 0) or 0)
    created = int(time.time())
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": created,
        "model": req.model or "minicpm-v46",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": getattr(result, "finish_reason", None) or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "system_fingerprint": "mlx-vlm-minicpm-v46",
        "performance": {
            "elapsed_seconds": round(elapsed, 3),
            "prompt_tps": round(float(getattr(result, "prompt_tps", 0.0) or 0.0), 2),
            "generation_tps": round(float(getattr(result, "generation_tps", 0.0) or 0.0), 2),
            "peak_memory_gb": round(float(getattr(result, "peak_memory", 0.0) or 0.0), 2),
        },
    }
