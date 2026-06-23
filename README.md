# MiniCPM-V 4.6 MLX Deployment

在 Apple Silicon (M4 16GB) 上用 MLX 部署 MiniCPM-V 4.6 多模态视觉理解模型，提供 OpenAI 兼容 API。

## 环境要求

- macOS Apple Silicon (M4/M3/M2)
- Python 3.11+
- 16GB+ 内存

## 安装

```bash
mkdir -p ~/ai/minicpm-v46 && cd ~/ai/minicpm-v46
/opt/homebrew/bin/python3.13 -m venv venv
source venv/bin/activate
pip install mlx mlx-lm mlx-vlm transformers pillow fastapi uvicorn requests psutil huggingface_hub
```

首次运行时会自动从 HuggingFace 下载模型 `mlx-community/MiniCPM-V-4.6-mxfp4`（~2GB）。

## 启动服务

### 1. 启动 MiniCPM-V46 API

```bash
cd ~/ai/minicpm-v46
source venv/bin/activate
uvicorn server:app --host 0.0.0.0 --port 8001
```

> 端口 8000 常被 Docker 占用，推荐 8001。如需改端口，对应的 Miloco 配置也要同步修改。

### 2. 接入 Miloco（已安装的前提下）

```bash
miloco-cli config set \
  model.omni.model minicpm-v46 \
  model.omni.base_url http://127.0.0.1:8001/v1 \
  model.omni.api_key local-minicpm
```

Miloco 会自动重启后端并使新配置生效。

### 3. 确认服务运行状态

```bash
# MiniCPM-V46
curl -s http://127.0.0.1:8001/health

# Miloco 后端
curl -s http://127.0.0.1:1810/health
miloco-cli service status
```

## 模型信息

| 项目 | 说明 |
|------|------|
| 模型 | `mlx-community/MiniCPM-V-4.6-mxfp4` |
| 量化 | mxfp4（MLX 原生量化） |
| 大小 | ~2.0 GB |
| 后端 | MLX / mlx-vlm |

## API 接口

### 健康检查

```bash
curl http://127.0.0.1:8000/health
```

### 模型列表

```bash
curl http://127.0.0.1:8000/v1/models
```

### Vision Chat

```bash
./curl_example.sh
```

或直接调用：

```bash
PORT=8000
IMG_B64=$(base64 -i test.jpg | tr -d '\n')

curl -s http://127.0.0.1:${PORT}/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"minicpm-v46\",
    \"messages\": [
      {
        \"role\": \"user\",
        \"content\": [
          {\"type\": \"text\", \"text\": \"图片里有什么？请识别所有可见文字。\"},
          {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,${IMG_B64}\"}}
        ]
      }
    ],
    \"max_tokens\": 256
  }"
```

## 测试

### 方案 A：本地图片理解测试

```bash
cd ~/ai/minicpm-v46
source venv/bin/activate
python test.py
```

输出示例：
```
===== MODEL OUTPUT =====
这张图片是一个包含文字和图形的框。顶部蓝色背景写着"MiniCPM-V 4.6 MLX TEST"。
设备信息包括"Device: Apple M4 16GB"和"Backend: MLX / mlx-vlm"。
OCR文字显示为"HELLO 2026"。右侧有黄色圆形图形。
===== END OUTPUT =====

===== PERFORMANCE =====
First token time: 1.067s
Generation wall time: 2.53s
Generation throughput: 60.13 tok/s
MLX peak memory: 2.68 GB
```

### 方案 B：直接调 Vision API

```bash
cd ~/ai/minicpm-v46
PORT=${PORT:-8001}
IMG_B64=$(base64 -i test.jpg | tr -d '\n')

curl -s http://127.0.0.1:$PORT/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"minicpm-v46\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"图片里有什么？请识别所有可见文字。\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,$IMG_B64\"}}
      ]
    }],
    \"max_tokens\": 256
  }" | python3 -m json.tool
```

或直接运行脚本：

```bash
PORT=8001 ./curl_example.sh
```

### 方案 C：通过 Miloco omni_client 调用

```bash
/Users/anshi/.local/share/uv/tools/miloco/bin/python - <<'PY'
import asyncio, base64, json
from pathlib import Path
from miloco.config import get_settings
from miloco.perception.engine.config import OmniConfig
from miloco.perception.engine.omni.omni_client import call_omni, resolve_live_omni_config

img = base64.b64encode(Path('~/ai/minicpm-v46/test.jpg').expanduser().read_bytes()).decode()
conf = resolve_live_omni_config(OmniConfig())

payload = {
    'system_prompt': '你是 Miloco 本地感知模型。请识别图片内容。',
    'user_content': '图片里有什么文字？',
    'crops': [{'media_type': 'image/jpeg', 'data': img}],
}

async def go():
    raw = await call_omni(payload, conf, type='on_demand')
    print(raw['choices'][0]['message']['content'])

asyncio.run(go())
PY
```

### 方案 D：Miloco 连通性探测

```bash
TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/.openclaw/miloco/config.json'))['server']['token'])")
curl -s http://127.0.0.1:1810/api/admin/omni-config/test \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{}' | python3 -m json.tool
```

期望返回 `"ok": true, "message": "连接正常，模型可用"`。

## 性能 (Apple M4 16GB)

| 指标 | 数值 |
|------|------|
| 模型加载 | ~3 秒 |
| 首 Token | ~1 秒 |
| 生成速度 | ~60 tok/s |
| Prompt 速度 | ~200 tok/s |
| 峰值内存 (MLX) | ~2.7 GB |
| 进程内存 | ~0.7 GB |

## 文件说明

| 文件 | 说明 |
|------|------|
| `server.py` | FastAPI OpenAI 兼容接口 |
| `test.py` | 图片理解测试脚本 |
| `curl_example.sh` | curl 调用示例 |
| `test.jpg` | 测试图片 |

## 接入 Miloco

将 Miloco 的多模态感知模型切到本地 MiniCPM-V46：

```bash
miloco-cli config set \
  model.omni.model minicpm-v46 \
  model.omni.base_url http://127.0.0.1:8001/v1 \
  model.omni.api_key local-minicpm
```

Miloco 会自动重启后端，新配置即时生效。验证连通性见上方「方案 D」。

若切回小米 MiMo：

```bash
miloco-cli config set \
  model.omni.model xiaomi/mimo-v2.5 \
  model.omni.base_url https://api.xiaomimimo.com/v1 \
  model.omni.api_key <小米 API Key>
```

### 调用链路

```
Miloco perception / omni
  → http://127.0.0.1:8001/v1/chat/completions
  → server.py (FastAPI)
  → mlx-vlm
  → mlx-community/MiniCPM-V-4.6-mxfp4
  → Apple Silicon MLX
```
