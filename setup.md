# LlamaShift — Setup & Deployment Guide

This guide covers installing `llama.cpp`, configuring `config.json`, running LlamaShift in single-port or multi-port mode, connecting OpenAI-compatible clients, and deploying with systemd or Docker.

---

## 1. Prerequisites

- **Python 3.10+**
- **`llama-server`** compiled from [llama.cpp](https://github.com/ggml-org/llama.cpp) (with CUDA, ROCm, Vulkan, Metal, or CPU backend)
- **GGUF models** stored in a local directory (default: `~/models`)
- *(Optional)* `nvidia-smi` (NVIDIA), `amd-smi` / `rocm-smi` / `rocminfo` (AMD Linux), or built-in macOS tools (`sysctl`, `vm_stat`, `system_profiler`) for live telemetry

---

## 2. Build `llama.cpp`

Choose the backend matching your hardware:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# NVIDIA (CUDA)
cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j

# AMD (ROCm)
cmake -B build -DGGML_HIP=ON && cmake --build build --config Release -j

# Apple Silicon (Metal)
cmake -B build -DGGML_METAL=ON && cmake --build build --config Release -j

# Cross-platform GPU (Vulkan)
cmake -B build -DGGML_VULKAN=ON && cmake --build build --config Release -j

# CPU only
cmake -B build && cmake --build build --config Release -j
```

Your binary will typically be at `llama.cpp/build/bin/llama-server`.

---

## 3. Configure `config.json`

Copy the shipped template to create your local configuration:

```bash
cp config.json.template config.json
```

Key top-level fields:

| Field | Description | Default |
|---|---|---|
| `binaryPath` | Full path to your `llama-server` executable | — |
| `dataDir` | Directory containing your `.gguf` files | `"~/models"` |
| `mode` | `"single_port"` (auto-swap on `masterPort`) or `"multi_port"` | `"single_port"` |
| `masterPort` | Shared inference port in `single_port` mode | `9000` |
| `serverPort` | LlamaShift dashboard & management API port | `8002` |
| `bindHost` | Bind address (`"127.0.0.1"` for local-only, `"0.0.0.0"` for LAN) | `"0.0.0.0"` |
| `managementApiKey` | Optional API key protecting `/api/*` and WebSocket telemetry | `""` |
| `allowedOrigins` | Optional extra CORS/CSRF/WebSocket origins (e.g. `["http://localhost:3000"]`) | `[]` |

Per-model fields inside `"models"`:

```json
{
    "my_model": {
        "id": "my_model",
        "name": "My Local Model",
        "size": "5GB",
        "desc": "Short description shown on the dashboard card",
        "gpu": "GPU 0",
        "devices": ["CPU0"],
        "dedicated": false,
        "filename": "model-filename.gguf",
        "port": 9000,
        "ctxSize": 16384,
        "nParallel": 1,
        "endpoint": "http://localhost:9000/v1",
        "maxTokens": 4096,
        "extraArgs": ["--flash-attn", "on"]
    }
}
```

Use llama.cpp device identifiers for `"devices"` (check with `llama-server --list-devices`), such as `CUDA0`, `ROCm0`, `Vulkan0`, `Metal0`, or `CPU0`. Multiple devices (e.g. `["ROCm0", "CUDA0"]` or `["CUDA0", "CUDA1"]`) enable multi-GPU layer splitting.

---

## 4. Download Models

You can download models directly from the dashboard or using the helper script:

```bash
# Accessible starter preset
python3 scripts/download_model.py qwen2.5-7b

# Download any GGUF from Hugging Face
python3 scripts/download_model.py --repo owner/repo-GGUF --file model-Q4_K_M.gguf
```

---

## 5. Run LlamaShift

### Manual start (repo checkout)
```bash
python3 server.py
```

### Pip-installed CLI
```bash
llamashift
```
Uses `$LLAMASHIFT_HOME` (default `~/.llamashift`) for `config.json`.

### systemd (Linux)
```bash
sudo ./install_service.sh
sudo systemctl status llamashift
```

### Docker Compose (Linux host)
```bash
cp config.json.template config.json
docker compose up -d
```
See `docker-compose.yml` for volume mounts and optional device mappings.

---

## 6. Connect OpenAI-Compatible Clients

Point any OpenAI-compatible tool (Open WebUI, Continue, Cursor, LiteLLM, Python `openai` SDK) at the unified LlamaShift gateway:

- **Base URL:** `http://localhost:8002/v1`
- **Model ID:** the model key from `config.json` (click the ID badge on any dashboard card to copy it)
- **Active models discovery:** `GET http://localhost:8002/api/active`

If connecting from a browser app hosted on a different origin (e.g., `http://localhost:3000`), add that origin to `"allowedOrigins"` in `config.json` or set `LLAMASHIFT_ALLOWED_ORIGINS`.

---

## 7. Security Note

If you bind to `0.0.0.0` (the default) on a shared network, set `"managementApiKey"` in `config.json` or restrict `"bindHost"` to `"127.0.0.1"`. LlamaShift logs a startup warning whenever it listens on a non-loopback address without an API key.
