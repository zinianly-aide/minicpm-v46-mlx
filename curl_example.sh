#!/usr/bin/env bash
set -euo pipefail

# If port 8000 is free, run server with:
#   source venv/bin/activate
#   uvicorn server:app --host 0.0.0.0 --port 8000
# This machine currently had port 8000 occupied during validation, so 8001 was used.
PORT="${PORT:-8000}"
IMAGE_PATH="${IMAGE_PATH:-test.jpg}"
IMG_B64=$(base64 -i "$IMAGE_PATH" | tr -d '\n')

curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON
{
  "model": "minicpm-v46",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "图片里有什么？请识别所有可见文字。"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,${IMG_B64}"}}
      ]
    }
  ],
  "max_tokens": 256
}
JSON
