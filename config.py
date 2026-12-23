#!/usr/bin/env python3
"""
Configuration management module for llama-shift server.
Handles config loading/saving, environment detection, and model management.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from collections import defaultdict

# ==================== CONSTANTS ====================
SERVER_PORT_KEY = "serverPort"
CONFIG_FILE = "config.json"
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Default runtime parameters that can be overridden per-model
DEFAULT_RUNTIME_PARAMS = {
    "ctxSize": 16384,
    "nParallel": 1,
    "nGpuLayers": 99,
    "temperature": 0.7,
    "maxTokens": 4096,
    "topP": 0.9,
    "batchSize": 2048,
    "threads": 0,
}

# MCP Server process tracking
_mcp_process = None
_mcp_lock = threading.Lock()

# Global config state
_CONFIG = None
_config_lock = threading.Lock()

# Models loaded from config.json (keyed by model_id)
_models_cache = None
_models_lock = threading.Lock()

# Log directory — derived from config appName (set after load)
LOG_DIR = None

# ─── Config File Watcher ──────────────────────────────────────────────────
_config_mtime = 0.0
_config_watcher_thread = None
_config_watcher_stop = threading.Event()
CONFIG_WATCH_INTERVAL = 5.0  # seconds between polls


def _config_watcher_loop():
    """Background thread that watches config.json for changes and auto-reloads."""
    global _config_mtime
    while not _config_watcher_stop.is_set():
        try:
            if os.path.exists(CONFIG_FILE):
                current_mtime = os.path.getmtime(CONFIG_FILE)
                if current_mtime != _config_mtime:
                    _config_mtime = current_mtime
                    print(f"[config] File changed — auto-reloading config...")
                    try:
                        reload_config()
                    except Exception as e:
                        print(f"[config] Auto-reload failed: {e}")
        except Exception as e:
            print(f"[config] Watcher error: {e}")
        _config_watcher_stop.wait(CONFIG_WATCH_INTERVAL)


def start_config_watcher():
    """Start the background config file watcher thread."""
    global _config_watcher_thread, _config_mtime
    if _config_watcher_thread is not None and _config_watcher_thread.is_alive():
        return  # already running

    # Initialize mtime so we don't reload on first start
    if os.path.exists(CONFIG_FILE):
        _config_mtime = os.path.getmtime(CONFIG_FILE)

    _config_watcher_stop.clear()
    _config_watcher_thread = threading.Thread(
        target=_config_watcher_loop, daemon=True, name="config-watcher"
    )
    _config_watcher_thread.start()
    print(f"[config] Auto-reload watcher started (polling every {CONFIG_WATCH_INTERVAL}s)")


def stop_config_watcher():
    """Stop the background config file watcher thread."""
    _config_watcher_stop.set()
    global _config_watcher_thread
    if _config_watcher_thread:
        _config_watcher_thread.join(timeout=3)
        _config_watcher_thread = None
    print("[config] Auto-reload watcher stopped")


# ─── Runtime Environment Detection ───────────────────────────────────────
def detect_environment():
    """Detect the runtime environment: linux-systemd, linux, windows, or docker."""
    system = platform.system().lower()
    
    # Check if running in Docker
    in_docker = False
    if os.path.exists("/.dockerenv"):
        in_docker = True
    else:
        try:
            with open("/proc/1/cgroup", "r") as f:
                if "docker" in f.read() or "kubepods" in f.read():
                    in_docker = True
        except (FileNotFoundError, PermissionError):
            pass
    
    if in_docker:
        return "docker"
    
    # Check if systemd is available (Linux with systemd)
    if system == "linux":
        try:
            result = subprocess.run(["systemctl", "--version"], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                return "linux-systemd"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return "linux"
    
    if system == "windows":
        return "windows"

    if system == "darwin":
        return "macos"

    return "linux"  # fallback


RUNTIME_ENV = detect_environment()
IS_WINDOWS = RUNTIME_ENV == "windows"
IS_LINUX = RUNTIME_ENV.startswith("linux")
IS_MACOS = RUNTIME_ENV == "macos"
IS_DOCKER = RUNTIME_ENV == "docker"
HAS_SYSTEMD = RUNTIME_ENV == "linux-systemd"

print(f"[env] Runtime: {RUNTIME_ENV} (systemd={HAS_SYSTEMD}, docker={IS_DOCKER}, windows={IS_WINDOWS}, macos={IS_MACOS})")


# ─── Config Management ─────────────────────────────────────────────────────
def get_server_port():
    """Get the server port from config, with default fallback."""
    config = _CONFIG if _CONFIG is not None else load_config()
    return config.get(SERVER_PORT_KEY, 8002)


def get_bind_host():
    """HTTP/WS bind host: LLAMASHIFT_HOST env, then config bindHost, default 0.0.0.0."""
    env_host = os.environ.get("LLAMASHIFT_HOST")
    if env_host:
        return env_host.strip()
    if _CONFIG is not None:
        cfg_host = _CONFIG.get("bindHost")
        if cfg_host:
            return str(cfg_host).strip()
    return "0.0.0.0"


def _port_setting(env_name, config_key, default):
    """Port from env var first, then config.json, else default; invalid values fall back."""
    raw = os.environ.get(env_name)
    if raw is None and _CONFIG is not None:
        raw = _CONFIG.get(config_key)
    if raw is None:
        return default
    try:
        port = int(raw)
        if 1 <= port <= 65535:
            return port
    except (TypeError, ValueError):
        pass
    print(f"[config] Ignoring invalid {env_name}/{config_key} value {raw!r}, using {default}")
    return default


DEFAULT_WS_PORT = 28002
DEFAULT_MCP_PORT = 28003


def get_ws_port():
    """WebSocket telemetry port: WS_PORT env, then config wsPort, default 28002."""
    return _port_setting("WS_PORT", "wsPort", DEFAULT_WS_PORT)


def get_mcp_port():
    """MCP server port: MCP_PORT env, then config mcpPort, default 28003."""
    return _port_setting("MCP_PORT", "mcpPort", DEFAULT_MCP_PORT)


def get_allowed_origins():
    """Extra allowed CORS/CSRF/WebSocket origins from LLAMASHIFT_ALLOWED_ORIGINS env or config allowedOrigins."""
    origins = set()
    env_val = os.environ.get("LLAMASHIFT_ALLOWED_ORIGINS", "")
    if env_val:
        for item in env_val.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned:
                origins.add(cleaned)
    cfg_origins = (_CONFIG or {}).get("allowedOrigins")
    if isinstance(cfg_origins, list):
        for item in cfg_origins:
            if isinstance(item, str):
                cleaned = item.strip().rstrip("/")
                if cleaned:
                    origins.add(cleaned)
    return origins


def get_drain_timeout():
    """Seconds a model swap waits for in-flight gateway requests (config drainTimeoutSeconds)."""
    try:
        return max(0.0, float((_CONFIG or {}).get("drainTimeoutSeconds", 60)))
    except (TypeError, ValueError):
        return 60.0


CONFIG_TEMPLATE = "config.json.template"

_BINARY_PLACEHOLDERS = ("", "/path/to/llama-server", "path/to/llama-server")

MODEL_TEMPLATES = [
    {
        "id": "qwen3_32b",
        "name": "Qwen 3 32B",
        "category": "general",
        "vramHint": "~20 GB (Q4_K_M)",
        "summary": "Strong general-purpose, reasoning, and tool-calling model.",
        "config": {
            "name": "Qwen 3 32B",
            "size": "20GB",
            "desc": "Alibaba Qwen 3 32B — strong general, reasoning, and agentic tool use",
            "filename": "Qwen3-32B-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.6,
            "topP": 0.95,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--jinja"],
        },
    },
    {
        "id": "qwen3_coder_30b",
        "name": "Qwen 3 Coder 30B-A3B",
        "category": "coding",
        "vramHint": "~19 GB (Q4_K_M)",
        "summary": "Fast MoE coding assistant tuned for SWE and repository tasks.",
        "config": {
            "name": "Qwen 3 Coder 30B-A3B",
            "size": "19GB",
            "desc": "Qwen 3 Coder 30B-A3B MoE — fast long-context coding and tool use",
            "filename": "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 65536,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.2,
            "topP": 0.9,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--jinja"],
        },
    },
    {
        "id": "qwen25_7b",
        "name": "Qwen 2.5 7B Instruct",
        "category": "small",
        "vramHint": "~5 GB (Q4_K_M)",
        "summary": "Lightweight, responsive all-rounder for 8 GB GPUs or laptops.",
        "config": {
            "name": "Qwen 2.5 7B Instruct",
            "size": "5GB",
            "desc": "Compact 7B instruction model — fast on 8 GB GPUs",
            "filename": "qwen2.5-7b-instruct-q4_k_m.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 2,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.7,
            "topP": 0.9,
            "maxTokens": 4096,
            "flashAttention": True,
        },
    },
    {
        "id": "gemma4_31b",
        "name": "Gemma 4 31B-it Vision",
        "category": "vision",
        "vramHint": "~20 GB (Q4_K_M + mmproj)",
        "summary": "Dense multimodal model supporting image and text prompts.",
        "config": {
            "name": "Gemma 4 31B-it Vision",
            "size": "20.4GB",
            "desc": "Google Gemma 4 31B-it — multimodal reasoning and vision",
            "filename": "gemma-4-31B-it-UD-Q4_K_XL.gguf",
            "mmproj": "mmproj-gemma-4-31B-it-BF16.gguf",
            "port": 9000,
            "ctxSize": 65536,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.6,
            "topP": 0.95,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
        },
    },
    {
        "id": "gemma3_12b",
        "name": "Gemma 3 12B-it",
        "category": "general",
        "vramHint": "~8 GB (Q4_K_M)",
        "summary": "Balanced mid-size model ideal for 12–16 GB VRAM GPUs.",
        "config": {
            "name": "Gemma 3 12B-it",
            "size": "8GB",
            "desc": "Google Gemma 3 12B-it — balanced everyday assistant for 12 GB+ GPUs",
            "filename": "google_gemma-3-12b-it-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.7,
            "topP": 0.9,
            "maxTokens": 4096,
            "flashAttention": True,
        },
    },
    {
        "id": "deepseek_r1_32b",
        "name": "DeepSeek R1 Distill 32B",
        "category": "reasoning",
        "vramHint": "~20 GB (Q4_K_M)",
        "summary": "Step-by-step chain-of-thought reasoning with DeepSeek tags.",
        "config": {
            "name": "DeepSeek R1 Distill 32B",
            "size": "20GB",
            "desc": "DeepSeek R1 Distill Qwen 32B — deep reasoning and math",
            "filename": "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.6,
            "topP": 0.95,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--reasoning-format", "deepseek"],
        },
    },
    {
        "id": "llama33_70b",
        "name": "Llama 3.3 70B Instruct",
        "category": "general",
        "vramHint": "~40 GB (Q4_K_M)",
        "summary": "Flagship 70B model for 48 GB+ workstation GPUs or multi-GPU.",
        "config": {
            "name": "Llama 3.3 70B Instruct",
            "size": "40GB",
            "desc": "Meta Llama 3.3 70B — flagship instruction model (multi-GPU / 48 GB+)",
            "filename": "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 1024,
            "temperature": 0.6,
            "topP": 0.9,
            "maxTokens": 4096,
            "kvQuant": "q4_0",
            "flashAttention": True,
        },
    },
    {
        "id": "llama31_8b",
        "name": "Llama 3.1 8B Instruct",
        "category": "small",
        "vramHint": "~5.5 GB (Q4_K_M)",
        "summary": "Fast, dependable 8B classic for 8 GB GPUs and quick drafts.",
        "config": {
            "name": "Llama 3.1 8B Instruct",
            "size": "5.5GB",
            "desc": "Meta Llama 3.1 8B — fast general-purpose model for 8 GB GPUs",
            "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 2,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.7,
            "topP": 0.9,
            "maxTokens": 4096,
            "flashAttention": True,
        },
    },
    {
        "id": "mistral_small_24b",
        "name": "Mistral Small 3.1 24B",
        "category": "general",
        "vramHint": "~15 GB (Q4_K_M)",
        "summary": "Crisp instruction following and reliable structured tool calls.",
        "config": {
            "name": "Mistral Small 3.1 24B",
            "size": "15GB",
            "desc": "Mistral Small 3.1 24B — fast 16–24 GB model with strong tool calling",
            "filename": "Mistral-Small-3.1-24B-Instruct-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 32768,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.3,
            "topP": 0.9,
            "maxTokens": 4096,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--jinja"],
        },
    },
    {
        "id": "devstral_24b",
        "name": "Devstral 24B",
        "category": "coding",
        "vramHint": "~15 GB (Q4_K_M)",
        "summary": "Agentic software engineering model built for multi-file edits.",
        "config": {
            "name": "Devstral 24B",
            "size": "15GB",
            "desc": "Mistral Devstral 24B — specialized agentic software engineering",
            "filename": "Devstral-Small-24B-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 65536,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.15,
            "topP": 0.9,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--jinja"],
        },
    },
    {
        "id": "phi4_14b",
        "name": "Phi-4 14B",
        "category": "reasoning",
        "vramHint": "~9 GB (Q4_K_M)",
        "summary": "High-density STEM & reasoning model that fits 12 GB GPUs.",
        "config": {
            "name": "Phi-4 14B",
            "size": "9GB",
            "desc": "Microsoft Phi-4 14B — compact STEM and reasoning powerhouse",
            "filename": "phi-4-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 16384,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.4,
            "topP": 0.9,
            "maxTokens": 4096,
            "flashAttention": True,
        },
    },
    {
        "id": "gpt_oss_20b",
        "name": "GPT-OSS 20B",
        "category": "reasoning",
        "vramHint": "~13 GB (Q4_K_M)",
        "summary": "Open-weight reasoning and function-calling assistant for 16 GB+ GPUs.",
        "config": {
            "name": "GPT-OSS 20B",
            "size": "13GB",
            "desc": "Open-weight 20B reasoning & tool-use model",
            "filename": "gpt-oss-20b-Q4_K_M.gguf",
            "port": 9000,
            "ctxSize": 65536,
            "nParallel": 1,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.6,
            "topP": 0.95,
            "maxTokens": 8192,
            "kvQuant": "q8_0",
            "flashAttention": True,
            "extraArgs": ["--jinja"],
        },
    },
    {
        "id": "nomic_embed",
        "name": "Nomic Embed Text v1.5",
        "category": "embeddings",
        "vramHint": "~0.5 GB (F16 / Q8_0)",
        "summary": "Always-on dedicated embedding model for RAG and semantic search.",
        "config": {
            "name": "Nomic Embed Text v1.5",
            "size": "0.5GB",
            "desc": "Dedicated local embedding server for RAG and vector search",
            "filename": "nomic-embed-text-v1.5.Q8_0.gguf",
            "port": 9010,
            "dedicated": True,
            "ctxSize": 8192,
            "nParallel": 4,
            "nGpuLayers": 99,
            "batchSize": 2048,
            "temperature": 0.0,
            "topP": 1.0,
            "maxTokens": 512,
            "extraArgs": ["--embedding", "--pooling", "mean"],
        },
    },
]


def detect_llama_server_candidates():
    """Return deduplicated executable llama-server paths found on this machine."""
    raw_candidates = []

    for env_key in ("LLAMA_SERVER_BIN", "LLAMASHIFT_BINARY_PATH"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            raw_candidates.append(os.path.expanduser(val))

    for bin_name in (("llama-server.exe", "llama-server") if IS_WINDOWS else ("llama-server",)):
        found = shutil.which(bin_name)
        if found:
            raw_candidates.append(found)

    if IS_WINDOWS:
        local_app = os.environ.get("LOCALAPPDATA") or ""
        common = [
            "~/llama.cpp/build/bin/Release/llama-server.exe",
            "~/llama.cpp/build/bin/llama-server.exe",
            "~/llama.cpp/llama-server.exe",
            os.path.join(local_app, "llama.cpp", "llama-server.exe") if local_app else "",
            "C:/llama.cpp/llama-server.exe",
            "C:/Program Files/llama.cpp/llama-server.exe",
            "./llama-server.exe",
        ]
    else:
        common = [
            "~/llama.cpp/build/bin/llama-server",
            "~/llama.cpp/build/llama-server",
            "~/llama.cpp/llama-server",
            "~/bin/llama-server",
            "~/.local/bin/llama-server",
            "~/.llama/llama-server",
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            "/usr/bin/llama-server",
            "/opt/llama.cpp/build/bin/llama-server",
            "./llama.cpp/build/bin/llama-server",
            "./llama-server",
        ]

    for p in common:
        if p:
            raw_candidates.append(os.path.abspath(os.path.expanduser(p)))

    results = []
    seen = set()
    for p in raw_candidates:
        if not p or not os.path.isfile(p):
            continue
        if not IS_WINDOWS and not os.access(p, os.X_OK):
            continue
        real = os.path.realpath(p)
        if real in seen:
            continue
        seen.add(real)
        results.append(p)
    return results


def detect_llama_server_binary():
    """Return the preferred detected llama-server binary path, or None."""
    candidates = detect_llama_server_candidates()
    return candidates[0] if candidates else None


def prefill_binary_path(cfg):
    """Prefill cfg['binaryPath'] if empty/placeholder and llama-server is detected."""
    if not isinstance(cfg, dict):
        return False
    current = str(cfg.get("binaryPath") or "").strip()
    if current not in _BINARY_PLACEHOLDERS:
        return False
    detected = detect_llama_server_binary()
    if not detected:
        return False
    cfg["binaryPath"] = detected
    print(f"[config] Auto-detected llama-server: {detected}")
    return True


_APP_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


def _sanitize_app_name(app_name):
    """Ensure appName cannot traverse outside ~/logs/."""
    name = str(app_name or "llamashift").strip()
    if not name or name in (".", "..") or not _APP_NAME_RE.match(name):
        return "llamashift"
    return name


def _compute_log_dir(cfg):
    app_name = _sanitize_app_name((cfg or {}).get("appName", "llamashift"))
    return os.path.join(os.path.expanduser("~/logs"), app_name)


def load_config():
    """Load the full config from config.json.

    Never overwrites an existing (even temporarily corrupt) config.json with
    the template. Only seeds config.json from the template when the file does
    not exist yet.
    """
    with _config_lock:
        if os.path.isfile(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                if not isinstance(cfg, dict):
                    raise ValueError("config root must be a JSON object")
                if prefill_binary_path(cfg):
                    _save_config_unlocked(cfg)
                print(f"[config] Loaded {len(cfg.get('models', {}))} models, mode={cfg.get('mode', 'single_port')}")
                return cfg
            except Exception as e:
                print(f"[config] Failed to load {CONFIG_FILE}: {e}; preserving file on disk")
                if isinstance(_CONFIG, dict):
                    return dict(_CONFIG)
                return {"mode": "single_port", "models": {}}

        # File does not exist yet — seed from template if available
        if os.path.exists(CONFIG_FILE):
            # e.g., Docker bind mount created an empty directory for missing config.json
            print(f"[config] {CONFIG_FILE} exists but is not a regular file; using defaults")
            return {"mode": "single_port", "models": {}}

        if os.path.isfile(CONFIG_TEMPLATE):
            print(f"[config] {CONFIG_FILE} not found — copying {CONFIG_TEMPLATE} -> {CONFIG_FILE}")
            try:
                with open(CONFIG_TEMPLATE, "r", encoding="utf-8") as f:
                    template = json.load(f)
                prefill_binary_path(template)
                _save_config_unlocked(template)
                print(f"[config] Loaded template with {len(template.get('models', {}))} models")
                return template
            except Exception as e:
                print(f"[config] Failed to load template: {e}, using defaults")

        return {"mode": "single_port", "models": {}}


def _save_config_unlocked(cfg):
    """Write cfg atomically to CONFIG_FILE. Caller must hold _config_lock."""
    global _config_mtime
    config_abs = os.path.abspath(CONFIG_FILE)
    parent = os.path.dirname(config_abs) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=".config.json.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(cfg, f, indent=4)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, config_abs)
        tmp_path = None
        try:
            _config_mtime = os.path.getmtime(CONFIG_FILE)
        except OSError:
            pass
        return True
    except Exception as e:
        print(f"[config] Failed to save config: {e}")
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def save_config(cfg):
    """Persist full config atomically back to config.json."""
    with _config_lock:
        return _save_config_unlocked(cfg)


def reload_config():
    """Reload config from file in-place, invalidate cache, and update LOG_DIR."""
    global _CONFIG, _models_cache, LOG_DIR
    new_cfg = load_config()
    with _models_lock:
        if isinstance(_CONFIG, dict):
            _CONFIG.clear()
            _CONFIG.update(new_cfg)
        else:
            _CONFIG = new_cfg
        _models_cache = None
        LOG_DIR = _compute_log_dir(_CONFIG)
        log_dir = LOG_DIR
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError as e:
        print(f"[config] Failed to create log dir {log_dir}: {e}")
    try:
        if float(_CONFIG.get("idleTimeoutSeconds", 0) or 0) > 0:
            from process import start_idle_reaper
            start_idle_reaper()
    except Exception:
        pass


def invalidate_models_cache():
    """Drop the cached model registry; safe to call while holding _models_lock."""
    global _models_cache
    _models_cache = None


def save_mode(mode):
    """Update only the mode field and persist."""
    global _CONFIG
    with _models_lock:
        if _CONFIG is None:
            _CONFIG = load_config()
        _CONFIG["mode"] = mode
        invalidate_models_cache()
        cfg_snapshot = dict(_CONFIG)
    return save_config(cfg_snapshot)


# ─── Model Management ──────────────────────────────────────────────────────
def _ensure_log_dir():
    """Ensure LOG_DIR is initialized from config appName."""
    global LOG_DIR
    if LOG_DIR is None:
        cfg = _CONFIG if _CONFIG is not None else load_config()
        LOG_DIR = _compute_log_dir(cfg)
    os.makedirs(LOG_DIR, exist_ok=True)


def get_models():
    """Return the models dict from config, with logPath derived at runtime."""
    global _models_cache, LOG_DIR
    with _models_lock:
        if _models_cache is None:
            if LOG_DIR is None:
                LOG_DIR = _compute_log_dir(_CONFIG)
            raw = (_CONFIG.get("models", {}) if isinstance(_CONFIG, dict)
                   else load_config().get("models", {}))
            cache = {}
            for mid, cfg in raw.items():
                if not isinstance(cfg, dict):
                    continue
                c = dict(cfg)  # shallow copy
                safe_mid = os.path.basename(str(mid))
                c["logPath"] = os.path.join(LOG_DIR, f"{safe_mid}.log")
                cache[mid] = c
            _models_cache = cache
    return _models_cache


# Lightweight wrapper so existing code using MODELS.items(), MODELS[key],
# model_id in MODELS etc. continues to work while always reading fresh data.
class _ModelsProxy:
    """Dict-like proxy that calls get_models() on every access."""
    def __getitem__(self, key):
        return get_models()[key]
    def __contains__(self, key):
        return key in get_models()
    def __iter__(self):
        return iter(get_models())
    def __len__(self):
        return len(get_models())
    def get(self, key, default=None):
        return get_models().get(key, default)
    def items(self):
        return get_models().items()
    def keys(self):
        return get_models().keys()
    def values(self):
        return get_models().values()


MODELS = _ModelsProxy()


def get_global_mode():
    """Return the current mode setting."""
    return _CONFIG.get("mode", "single_port")


# Call it once at startup (after _CONFIG is initialized)
def init_config():
    """Initialize global config state - call this after module load."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    _ensure_log_dir()


def _human_size(size_bytes):
    """Convert bytes to human-readable size (e.g., 1.5 GB)."""
    if size_bytes == 0:
        return "0 B"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def reset_config_for_testing():
    """Reset config state - useful for testing."""
    global _CONFIG, _models_cache, LOG_DIR
    _CONFIG = None
    _models_cache = None
    LOG_DIR = None


# Initialize config at module load so LOG_DIR and _CONFIG are set before any request
init_config()
start_config_watcher()
