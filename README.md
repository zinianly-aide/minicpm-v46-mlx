# MiniCPM-V 4.6 MLX Deployment

在 Apple Silicon (M4 16GB) 上用 MLX 部署 MiniCPM-V 4.6 多模态视觉理解模型，提供 OpenAI 兼容 API。

## 环境要求

- macOS Apple Silicon (M4/M3/M2)
- Python 3.11+
- 16GB+ 内存

## 快速开始

```bash
cd ~/ai/minicpm-v46
source venv/bin/activate

# 启动 OpenAI 兼容 API
uvicorn server:app --host 0.0.0.0 --port 8000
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

```bash
python test.py
```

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

```bash
miloco-cli config set \
  model.omni.model minicpm-v46 \
  model.omni.base_url http://127.0.0.1:8001/v1 \
  model.omni.api_key local-minicpm
```
