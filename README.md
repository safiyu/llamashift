# LlamaShift

**Shift local LLMs seamlessly.** A GPU-aware web dashboard, dynamic model switcher, and unified OpenAI-compatible gateway for `llama.cpp`.

![Version](https://img.shields.io/badge/Version-1.0.0-00c8ff)
![Python](https://img.shields.io/badge/Python-3.10%2B-green)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Docker-lightgrey)

![LlamaShift Dashboard](static/Screenshot.png)

---

## Why LlamaShift?

Running several local GGUF models with `llama.cpp` usually means juggling terminal windows, ports, flags, and manual restarts. LlamaShift gives you one clean control panel and one fixed OpenAI endpoint:

- **Full-Screen Dual-Panel Dashboard** — Live CPU, RAM, and GPU gauge tiles on top, with a resizable side-by-side workspace underneath: **Model Switchboard** on the left and **Live Logs** (filter, wrap, auto-scroll, copy) docked open on the right. Includes **Cyber-Deck** and **Obsidian Studio** themes.
- **Unified OpenAI Gateway (`/v1/*`)** — Point Open WebUI, Continue, Cursor, or any OpenAI SDK at `http://localhost:8002/v1`. Requests route by model ID, cold-start stopped models automatically, stream SSE responses, and gracefully drain active requests before swapping.
- **Single-Port & Multi-Port Modes** — Run one model at a time on a shared port, run multiple models simultaneously on separate ports, or pin `dedicated` models onto secondary GPUs so they stay alive during single-port switches.
- **Cross-Platform Multi-GPU & Metal Telemetry** — Detects multiple NVIDIA CUDA GPUs (`nvidia-smi`), AMD ROCm GPUs (`amd-smi`, `rocm-smi`, `rocminfo`), and Apple Silicon / Metal (`sysctl`, `vm_stat`, `system_profiler`), plus real-time WebSocket streaming with automatic HTTP polling fallback.
- **Built-In Productivity Tools** — Speed & VRAM **Benchmark Runner**, slide-over **Chat Playground**, live-validated **JSON Config Editor**, **GGUF VRAM Estimator**, **Hugging Face Downloader**, and **MCP Server** for AI agent workflows.

---

## Quick Start

### What You Need
- **Python 3.10+**
- **`llama-server`** from [llama.cpp](https://github.com/ggml-org/llama.cpp) (CUDA, ROCm, Vulkan, Metal, or CPU build)
- One or more **`.gguf` model files** (default directory: `~/models`)

> Need help compiling `llama.cpp` for your GPU? See **[setup.md](setup.md)**.

### Option 1: Install with `pip` (Fastest)

```bash
pip install git+https://github.com/safiyu/llamashift.git
llamashift            # Opens dashboard at http://localhost:8002
llamashift --version  # Prints release and API version
```

Installed copies store `config.json`, logs, and state in `~/.llamashift` (override with `LLAMASHIFT_HOME`).

### Option 2: Clone & Run Manually

```bash
git clone https://github.com/safiyu/llamashift.git
cd llamashift
pip install -r requirements.txt

cp config.json.template config.json
# Edit config.json: set binaryPath, dataDir, and your models

python3 server.py     # Dashboard at http://localhost:8002
```

### Option 3: Interactive Installers

- **Linux / macOS:**
  ```bash
  chmod +x install_linux_mac.sh
  ./install_linux_mac.sh
  ```
- **Windows (GUI wizard):** Right-click `install_windows_gui.ps1` → **Run with PowerShell** (or double-click `install_windows.bat`).

The installers detect your Python environment and GPUs, scan for GGUF files, generate `config.json`, and optionally register a background service (`systemd` on Linux, Task Scheduler / NSSM on Windows).

### Option 4: Docker Compose (Linux Host)

```bash
git clone https://github.com/safiyu/llamashift.git
cd llamashift
cp config.json.template config.json
docker compose up -d --build
# Dashboard at http://localhost:8002
```

> **Note:** `docker-compose.yml` uses `privileged: true` and `pid: host` so the container can manage host `llama-server` processes and GPU devices. Only run on trusted machines.

---

## Connect Any OpenAI-Compatible Client

Point Open WebUI, Continue, Cursor, LiteLLM, or the OpenAI Python SDK at LlamaShift's unified gateway:

```bash
OPENAI_BASE_URL=http://localhost:8002/v1
```

Set `model` to any model ID from your `config.json` (click the ID pill on any dashboard card to copy it):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8002/v1", api_key="unused")
reply = client.chat.completions.create(
    model="my_model",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in reply:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

If you configure `openAiApiKey` in `config.json`, pass it as `api_key` (`Authorization: Bearer <key>`).

---

## How Ports Work (`single_port` vs `multi_port`)

| Global `mode` | Model `dedicated` | Port the model listens on |
|---|---|---|
| `multi_port` | `false` / `true` | Its own `port` |
| `single_port` | `false` *(default)* | **`masterPort`** (its own `port` is ignored) |
| `single_port` | `true` | Its own `port` (preserved during switches) |

- **`single_port` mode** collapses all non-dedicated models onto `masterPort` (default `9000`). Starting a new model gracefully drains active `/v1` requests and stops the previous one.
- **`dedicated: true`** pins a helper/embedding/secondary-GPU model to its own port even in `single_port` mode.
- **`multi_port` mode** runs multiple models concurrently on their individual ports.
- `GET /api/active` always shows each running model's **effective** port and endpoint.

---

## Downloading Models

Use the built-in Hugging Face Hub search in the UI/API, or run the helper script:

```bash
# Starter presets for 8–16 GB GPUs
python3 scripts/download_model.py qwen2.5-7b
python3 scripts/download_model.py llama-3.1-8b
python3 scripts/download_model.py gemma-3-12b

# Download any GGUF from Hugging Face
python3 scripts/download_model.py --repo owner/model-GGUF --file model-Q4_K_M.gguf
```

Install the optional dependency if needed: `pip install "huggingface_hub>=0.20.0"`.

---

## Configuration Reference

### Top-Level `config.json` Fields

| Field | Default | Description |
|---|---|---|
| `binaryPath` | — | Path to your `llama-server` executable |
| `dataDir` | `"~/models"` | Directory holding your `.gguf` files |
| `mode` | `"single_port"` | `"single_port"` or `"multi_port"` |
| `masterPort` | `9000` | Shared inference port in `single_port` mode |
| `serverPort` | `8002` | Dashboard, `/api/*`, and `/v1/*` gateway port |
| `bindHost` | `"0.0.0.0"` | Bind address (set `"127.0.0.1"` for local-only access) |
| `wsPort` / `mcpPort` | `28002` / `28003` | WebSocket telemetry and MCP server ports |
| `managementApiKey` | `""` | Optional API key required for `/api/*` and WebSocket telemetry |
| `openAiApiKey` | `""` | Optional API key required for `/v1/*` gateway requests |
| `allowedOrigins` | `[]` | Extra allowed CORS / CSRF / WebSocket origins (e.g. `["http://localhost:3000"]`) |
| `coldStartTimeoutSeconds` | `120` | Max seconds to wait when `/v1/*` auto-starts a stopped model |
| `idleTimeoutSeconds` | `0` | Auto-unload idle models after N seconds (`0` = disabled) |
| `idleReapDedicated` | `false` | Allow idle reaper to unload `dedicated` models |
| `drainTimeoutSeconds` | `60` | Max seconds to wait for in-flight `/v1` requests during a swap |
| `strictVram` | `false` | Block starts (`409`) when estimated VRAM exceeds available memory |
| `models` | `{}` | Dictionary of model configurations keyed by model ID |

### Model Entry Example

```json
{
  "models": {
    "qwen_7b": {
      "id": "qwen_7b",
      "name": "Qwen 2.5 7B Instruct",
      "filename": "qwen2.5-7b-instruct-q4_k_m.gguf",
      "port": 9000,
      "devices": ["CUDA0"],
      "ctxSize": 16384,
      "nParallel": 1,
      "nGpuLayers": 99,
      "kvQuant": "q8_0",
      "flashAttention": true
    }
  }
}
```

Key optional per-model fields: `dedicated`, `binaryPath` (override global binary), `devices` (defaults to `["CPU0"]`; supports `CUDA0`, `ROCm0`, `Vulkan0`, `Metal0`, `CPU0`, or multi-GPU arrays), `batchSize`, `threads`, `temperature`, `topP`, `maxTokens`, `kvQuant` (`q8_0`, `q4_0`, `q8_1`, `q5_0`, `q5_1`, `bf16`, `f16`), `flashAttention`, `draftModel`, `draftGpuLayers`, `mmproj`, and `extraArgs`.

### Environment Variables & Default Ports

| Variable | Overrides | Default |
|---|---|---|
| `LLAMASHIFT_HOME` | Data directory for `pip`-installed `llamashift` | `~/.llamashift` |
| `LLAMASHIFT_HOST` | `bindHost` | `0.0.0.0` |
| `LLAMASHIFT_ALLOWED_ORIGINS` | Comma-separated extra allowed origins | — |
| `WS_PORT` | `wsPort` | `28002` |
| `MCP_PORT` | `mcpPort` | `28003` |

---

## Security Notes

- **Use an API key on shared networks:** When listening on `0.0.0.0` without `managementApiKey`, LlamaShift prints a prominent `[WARN]` banner at startup. Set `managementApiKey` (and optionally `openAiApiKey`) or restrict `bindHost` to `"127.0.0.1"`.
- **Origin & CSRF protection:** Mutating `/api/*` requests and WebSocket upgrades enforce same-host `Origin` checks plus any entries in `allowedOrigins` / `LLAMASHIFT_ALLOWED_ORIGINS`.
- **VRAM & swap safety:** `POST /api/start` validates the binary and model file before stopping any running model, checks estimated VRAM via `vram.py`, and drains active `/v1` requests before killing the outgoing process.
- **Keep secrets out of git:** `config.json` and `config.json.*` (except `config.json.template`) are already in `.gitignore`.

---

## Service Management

```bash
# Linux (systemd)
sudo systemctl status llamashift
sudo systemctl restart llamashift
sudo journalctl -u llamashift -f

# Docker Compose
docker compose restart
docker compose logs -f

# Windows (Task Scheduler / NSSM)
Start-ScheduledTask -TaskName "LlamaShift"
nssm restart LlamaShift
```

---

<details>
<summary><strong>API Reference</strong> (OpenAI Gateway, Management, Models, Benchmarks, Hub & VRAM)</summary>

### Versioning
`GET /api/version` and `GET /api/health` return `{"version": "x.y.z", "apiVersion": N}` without authentication.

### OpenAI Gateway (`/v1/*`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/v1/models` | List configured models (alias: `/models`) |
| `POST` | `/v1/chat/completions` | Chat completions (auto-starts model, streams SSE) |
| `POST` | `/v1/completions` | Text completions |
| `POST` | `/v1/embeddings` | Embeddings |
| `POST` | `/v1/tokenize` / `/v1/untokenize` | Tokenize / untokenize |
| `POST` | `/v1/pass-through` | Forward raw request upstream |

### Management & Telemetry
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web UI dashboard |
| `GET` | `/api/health` | Liveness & version check |
| `GET` | `/api/version` | Release & API version |
| `GET` | `/api/status` | Full system, host, and model status snapshot |
| `GET` | `/api/active` | Currently running models with effective ports/endpoints |
| `GET` / `POST` | `/api/config` | Read config or switch `single_port` / `multi_port` mode |
| `GET` / `POST` | `/api/config/raw` | Read or atomically save/reload raw `config.json` |
| `GET` | `/api/devices` | Detected inference devices (CUDA / ROCm / Metal) |
| `GET` | `/api/gpu` | GPU telemetry (`nvidia`, `amd`, `metal`, and full `gpus` array) |
| `GET` | `/api/logs?model=ID&lines=N` | Tail model logs |
| `GET` | `/api/files` | List model files in `dataDir` |
| `GET` / `POST` | `/api/mcp` | Check status or start/stop MCP server |
| `POST` | `/api/restart` | Restart LlamaShift service |

### Models & Lifecycle
| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/models` | List or create models |
| `PATCH` | `/api/models` | Update model runtime parameters (`{model, updates}`) |
| `PUT` | `/api/models/{modelId}` | Replace a model's configuration |
| `DELETE` | `/api/models?model=ID` | Delete a model (`&delete_file=true`, `&force=true`) |
| `GET` | `/api/models/export` | Export model configs as JSON |
| `POST` | `/api/models/import` | Import model configs from JSON |
| `POST` | `/api/start` | Start a model (`{model, force?}`); returns VRAM `warnings` |
| `POST` | `/api/stop` | Stop a model |
| `POST` | `/api/start_all` / `/api/stop_all` | Start or stop all models |

### Benchmarks, Hugging Face Hub & VRAM
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/benchmark` | Run a speed & VRAM benchmark (`quick`, `standard`, `long_prefill`) |
| `GET` | `/api/benchmarks?model=ID` | Fetch benchmark history for a model |
| `GET` | `/api/hub/search?q=...&limit=N` | Search Hugging Face Hub for GGUF repos |
| `GET` | `/api/hub/files?repo=owner/name` | List `.gguf` / `.mmproj` files in a repo |
| `GET` | `/api/hub/downloads` | View active/recent download tasks |
| `GET` | `/api/vram/estimate?model=ID&ctx=N&ngl=N` | Estimate VRAM breakdown & recommended layers |

</details>

---

<details>
<summary><strong>Troubleshooting</strong></summary>

- **Missing Python dependencies (`websockets`, `mcp`, `httpx`):**
  Run `pip install -r requirements.txt` (inside your virtualenv if you use one).
- **`llama-server` not found or invalid:**
  Set `"binaryPath"` in `config.json` to the full executable path (e.g. `/path/to/llama.cpp/build/bin/llama-server` or `llama-server.exe`).
- **GPU not detected:**
  - **NVIDIA:** Confirm `nvidia-smi` works and rebuild `llama.cpp` with `-DGGML_CUDA=ON`.
  - **AMD (Linux):** Confirm `amd-smi metric` or `rocminfo` lists your GPU and rebuild with `-DGGML_HIP=ON`.
  - **Apple Silicon:** Rebuild with `-DGGML_METAL=ON` and select `Metal0`.
- **Port already in use:**
  Check what holds `8002` or `9000` (`sudo lsof -i :8002` on Linux/macOS, `netstat -ano | findstr :8002` on Windows) or change `serverPort` / `masterPort` in `config.json`.
- **Windows PowerShell blocks `install_windows_gui.ps1`:**
  Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or double-click `install_windows.bat`.

</details>

---

## Project Structure & Development

```
llamashift/
├── main.py                  # Server entrypoint (HTTP, gateway, WebSocket, MCP)
├── server.py                # Compatibility shim calling main.py
├── launcher.py              # `llamashift` console entry point for pip installs
├── api.py                   # REST API handlers & static file server
├── proxy.py                 # OpenAI-compatible /v1/* gateway & request draining
├── process.py               # Process lifecycle, host/GPU/Metal telemetry
├── config.py                # Config loading, auto-reload watcher & origin checks
├── telemetry.py             # WebSocket broadcast loop
├── vram.py                  # GGUF header parser & VRAM estimator
├── benchmark.py             # Speed & VRAM benchmark runner
├── downloader.py            # Hugging Face Hub search & downloads
├── mcp_server.py            # MCP server for AI agents
├── version.py               # Single source of truth for version & API_VERSION
├── scripts/download_model.py
├── static/                  # Dual-panel dashboard UI (HTML, CSS, JS)
├── tests/                   # Unit & E2E pytest suite
├── setup.md                 # Detailed build & deployment guide
└── config.json.template     # Starter configuration template
```

Run the test suite with:

```bash
pytest
```

---

## License

**Apache License 2.0** — See [LICENSE](LICENSE) for details.

Licensed under the Apache License, Version 2.0. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
