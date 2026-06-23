# MLX Anthropic API Server

A minimal server that exposes a local quantized [MLX](https://github.com/ml-explore/mlx) model (Qwen3.6-35B-A3B) via the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) format.

## Requirements

- **macOS** (Apple Silicon) — required for native MLX support
- **Python 3.11** or later

## Quick Start

```bash
# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server (default: localhost:8080)
python server.py

# Or choose a custom port:
python server.py 9000
```

## Configuration

Edit `config.json` before starting the server:

```json
{
  "model_path": "/path/to/your/model",
  "system_prompt": "",
  "max_tokens": 4096,
  "temperature": 0.7,
  "top_p": 0.9,
  "host": "localhost",
  "port": 8080
}
```

| Key             | Default   | Description                          |
|-----------------|-----------|--------------------------------------|
| `model_path`    | —         | Local path to the MLX model files    |
| `system_prompt` | `""`      | Optional system prompt injected into every conversation |
| `max_tokens`    | `4096`    | Maximum tokens in the response       |
| `temperature`   | `0.7`     | Sampling temperature (`null` = use default) |
| `top_p`         | `0.9`     | Nucleus sampling cutoff (`null` = use default) |
| `host`          | `localhost`| Bind address                         |
| `port`          | `8080`    | Bind port                            |

## Endpoints

| Method   | Path             | Description                       |
|----------|------------------|-----------------------------------|
| `POST`   | `/v1/messages`   | Anthropic Messages API (streaming & non-streaming) |
| `GET`    | `/health`        | Health check → `{"status": "ok"}` |

### Example: Non-streaming request

```bash
curl http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b",
    "messages": [{"role": "user", "content": "Hello, who are you?"}],
    "max_tokens": 256
  }'
```

### Example: Streaming request

```bash
curl http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b",
    "messages": [{"role": "user", "content": "Explain recursion."}],
    "max_tokens": 512,
    "stream": true
  }'
```

## Troubleshooting

- **"Model not found" error** — verify `model_path` in `config.json` points to the correct directory containing the MLX model files.
- **Port already in use** — start with a different port: `python server.py <port>`.
- **Out of memory** — use a smaller / more quantized model (e.g. 4-bit variants).
