#!/usr/bin/env python3
"""
API module for llama-shift server.
Handles HTTP API endpoints for model management, configuration, and control.
"""

import hmac
import http.server
import json
import os
import re
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid

import proxy
from version import __version__, API_VERSION

from config import (
    DEFAULT_RUNTIME_PARAMS, HAS_SYSTEMD, IS_DOCKER, IS_WINDOWS,
    RUNTIME_ENV, STATIC_DIR, CONFIG_FILE,
)

# ─── Global state ──────────────────────────────────────────────────────────
_server_ready = False
_server_ready_lock = threading.Lock()


def set_server_ready():
    """Mark the server as ready to accept requests."""
    global _server_ready
    with _server_ready_lock:
        _server_ready = True


def is_server_ready():
    """Check if the server is ready to accept requests."""
    with _server_ready_lock:
        return _server_ready


class ThreadedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """One thread per request, so a streaming /v1 call never blocks health checks or other requests."""
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


# ─── HTTP API Handler Class ────────────────────────────────────────────────
class SwitcherAPIHandler(http.server.BaseHTTPRequestHandler):
    """HTTP API handler for llama-shift server."""

    def log_message(self, format, *args):
        pass  # Suppress default logging

    def version_string(self):
        return f'llama-shift/{__version__}'

    def end_headers(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('X-XSS-Protection', '1; mode=block')
        self.send_header('Referrer-Policy', 'strict-origin-when-cross-origin')
        self.send_header('Permissions-Policy', 'geolocation=(), microphone=(), camera=()')

        origin = (self.headers.get('Origin') or '').strip().rstrip('/')
        from config import get_allowed_origins
        allowed_origins = get_allowed_origins()
        if origin and origin in allowed_origins:
            self.send_header('Access-Control-Allow-Origin', origin)
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS, PUT, DELETE, PATCH')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Pin-Session, Authorization, X-API-Key')
        self.send_header('Access-Control-Allow-Credentials', 'true')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    # Routes that stay open when managementApiKey is set: liveness and version.
    AUTH_EXEMPT_PATHS = ("/api/health", "/api/version")

    def _management_auth_ok(self, path):
        """Gate /api/* behind the optional managementApiKey (Bearer or X-API-Key)."""
        from config import _CONFIG
        if not path.startswith("/api/") or path in self.AUTH_EXEMPT_PATHS:
            return True
        key = _CONFIG.get("managementApiKey")
        if not key:
            return True

        presented = self.headers.get("X-API-Key", "")
        auth = self.headers.get("Authorization", "")
        if not presented and auth.startswith("Bearer "):
            presented = auth[len("Bearer "):].strip()
        if presented and hmac.compare_digest(presented.encode("utf-8"), str(key).encode("utf-8")):
            return True

        body = json.dumps({"error": "Unauthorized: a valid management API key is required"}).encode("utf-8")
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    # Maximum request body accepted on the /v1/* gateway path and management API.
    MAX_GATEWAY_BODY_BYTES = 64 * 1024 * 1024  # 64 MB
    MAX_MGMT_BODY_BYTES = 16 * 1024 * 1024     # 16 MB
    _ALLOWED_MODEL_EXTS = (".gguf", ".bin", ".mmproj")

    def _default_binary_path(self):
        from config import detect_llama_server_binary
        return detect_llama_server_binary() or "llama-server"

    def _read_request_body(self, max_bytes):
        """Read HTTP body supporting Content-Length and Transfer-Encoding: chunked.

        Returns (bytes, error_status, error_message).
        """
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    break
                size_str = line.split(b";", 1)[0].strip()
                if not size_str:
                    continue
                try:
                    chunk_len = int(size_str, 16)
                except ValueError:
                    return None, 400, "Invalid chunked request encoding"
                if chunk_len < 0:
                    return None, 400, "Negative chunk size"
                if chunk_len == 0:
                    # consume trailing headers up to blank line
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                total += chunk_len
                if total > max_bytes:
                    return None, 413, f"Payload exceeds {max_bytes} byte limit"
                data = self.rfile.read(chunk_len)
                if len(data) < chunk_len:
                    return None, 400, "Truncated chunked request body"
                chunks.append(data)
                # consume trailing CRLF
                self.rfile.readline(65536)
            return b"".join(chunks), None, None

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (ValueError, TypeError):
            return None, 400, "Invalid Content-Length header"
        if content_length < 0:
            return None, 400, "Negative Content-Length header"
        if content_length > max_bytes:
            return None, 413, f"Payload exceeds {max_bytes} byte limit"
        if content_length == 0:
            return b"", None, None
        return self.rfile.read(content_length), None, None

    def _read_json_body(self, path="", allow_empty=True, require_dict=True):
        """Read and decode a JSON request body safely. Sends error response on failure."""
        raw, err_code, err_msg = self._read_request_body(self.MAX_MGMT_BODY_BYTES)
        if err_code is not None:
            self.send_error_response(err_code, err_msg)
            return None, False
        try:
            body = raw.decode("utf-8") if raw else ""
        except UnicodeDecodeError:
            self.send_error_response(400, "Request body must be valid UTF-8")
            return None, False
        if not body:
            if allow_empty:
                return {}, True
            self.send_error_response(400, "Empty JSON request body")
            return None, False
        try:
            data = json.loads(body)
        except json.JSONDecodeError as e:
            if path == "/api/config/raw":
                self.send_error_response(
                    400,
                    f"JSON syntax error at line {e.lineno}, column {e.colno}: {e.msg}",
                    extra={"line": e.lineno, "column": e.colno},
                )
            else:
                self.send_error_response(400, "Invalid JSON body")
            return None, False
        except ValueError:
            self.send_error_response(400, "Invalid JSON body")
            return None, False
        if require_dict and not isinstance(data, dict):
            self.send_error_response(400, "JSON request body must be an object")
            return None, False
        return data, True

    def _csrf_ok(self, path):
        """Reject obvious browser cross-site / simple-request CSRF attempts on mutating /api/* routes."""
        if not path.startswith("/api/"):
            return True
        from config import get_allowed_origins
        allowed_origins = get_allowed_origins()
        origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        host = (self.headers.get("Host") or "").strip()
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()

        if sec_fetch_site == "cross-site" and origin not in allowed_origins:
            self.send_error_response(403, "Cross-site request blocked")
            return False

        if origin and origin not in allowed_origins:
            try:
                parsed = urllib.parse.urlparse(origin)
                origin_host = parsed.netloc
            except Exception:
                origin_host = ""
            if not host or origin_host != host:
                self.send_error_response(403, "Forbidden origin")
                return False

        if self.command in ("POST", "PUT", "PATCH"):
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
                self.send_error_response(415, "Unsupported Content-Type; use application/json")
                return False
        return True

    def _dispatch_gateway_proxy(self, path, query):
        """Route /v1/* (and legacy /models) through the OpenAI proxy.

        Called from BOTH do_GET and do_POST — BaseHTTPRequestHandler
        dispatches strictly by method, so the proxy must be reachable
        from each one. Returns True when the request was handled.
        """
        if not (path in ("/v1/models", "/models") or path.startswith("/v1/")):
            return False

        body = b""
        if self.command in ("POST", "PUT", "PATCH"):
            body, err_code, err_msg = SwitcherAPIHandler._read_request_body(
                self, self.MAX_GATEWAY_BODY_BYTES
            )
            if err_code is not None:
                self.send_error_response(err_code, err_msg)
                return True

        try:
            proxy.handle_request(self, self.command, path, query, body)
        except Exception as e:
            # Never let a proxy failure kill the handler thread without
            # a client-visible response.
            print(f"[gateway] proxy error: {e}")
            try:
                self.send_error_response(502, f"Gateway error: {e}")
            except Exception:
                pass
        return True

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # ── Unified OpenAI gateway: /v1/* (and legacy /models) ──
        if self._dispatch_gateway_proxy(path, query):
            return

        if not self._management_auth_ok(path):
            return

        if path == "/api/health":
            self.handle_api_health()
        elif path == "/api/version":
            self.handle_api_version()
        elif path == "/api/active":
            self.handle_api_active()
        elif path == "/api/status":
            self.handle_api_status()
        elif path == "/api/gpu":
            self.handle_api_gpu()
        elif path == "/api/config":
            self.handle_api_config_get()
        elif path == "/api/config/raw":
            self.handle_api_config_raw_get()
        elif path == "/api/logs":
            self.handle_api_logs(query)
        elif path == "/api/models/export":
            self.handle_api_models_export()
        elif path == "/api/models":
            self.handle_api_models_get()
        elif path == "/api/devices":
            self.handle_api_devices()
        elif path == "/api/templates":
            self.handle_api_templates()
        elif path == "/api/mcp":
            self.handle_api_mcp_status()
        elif path == "/api/files":
            self.handle_api_files()
        elif path == "/api/hub/search":
            self.handle_api_hub_search(query)
        elif path == "/api/hub/files":
            self.handle_api_hub_files(query)
        elif path == "/api/hub/downloads":
            self.handle_api_hub_downloads()
        elif path == "/api/vram/estimate":
            self.handle_api_vram_estimate(query)
        elif path == "/api/benchmarks":
            self.handle_api_benchmarks(query)
        else:
            self.serve_static(path)

    def do_PUT(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if not self._management_auth_ok(path):
            return
        if not self._csrf_ok(path):
            return

        if path == "/api/config/raw":
            data, ok = self._read_json_body(path=path, allow_empty=False, require_dict=False)
            if not ok:
                return
            self.handle_api_config_raw_post(data)
        elif path.startswith("/api/models/"):
            model_id = urllib.parse.unquote(path[len("/api/models/"):])
            if model_id:
                data, ok = self._read_json_body(path=path, allow_empty=False, require_dict=True)
                if not ok:
                    return
                self.handle_api_model_put(model_id, data)
            else:
                self.send_error_response(400, "Missing model id")
        else:
            self.send_error_response(404, "Endpoint not found")

    def do_PATCH(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if not self._management_auth_ok(path):
            return
        if not self._csrf_ok(path):
            return

        if path == "/api/models":
            data, ok = self._read_json_body(path=path, allow_empty=False, require_dict=True)
            if not ok:
                return
            self.handle_api_model_patch(data)
        else:
            self.send_error_response(404, "Endpoint not found")

    def do_DELETE(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if not self._management_auth_ok(path):
            return
        if not self._csrf_ok(path):
            return

        if path == "/api/models":
            query = urllib.parse.parse_qs(parsed_url.query)
            model_id = query.get("model", [None])[0]
            delete_file = query.get("delete_file", ["false"])[0].lower() in ("true", "1", "yes")
            force = query.get("force", ["false"])[0].lower() in ("true", "1", "yes")
            self.handle_api_model_delete(model_id, delete_file=delete_file, force=force)
        else:
            self.send_error_response(404, "Endpoint not found")

    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # ── Unified OpenAI gateway: POST /v1/chat/completions, /v1/completions,
        #    /v1/embeddings, /v1/tokenize, ... ──
        if self._dispatch_gateway_proxy(path, query):
            return

        if not self._management_auth_ok(path):
            return
        if not self._csrf_ok(path):
            return

        if path in ["/api/start", "/api/stop", "/api/stop_all", "/api/start_all",
                    "/api/config", "/api/config/raw", "/api/mcp", "/api/restart",
                    "/api/models", "/api/models/import", "/api/benchmark"]:
            require_dict = path != "/api/config/raw"
            allow_empty = path not in ("/api/config/raw", "/api/models", "/api/models/import", "/api/benchmark")
            data, ok = self._read_json_body(path=path, allow_empty=allow_empty, require_dict=require_dict)
            if not ok:
                return

            handler_map = {
                "/api/start": lambda d: self.handle_api_start(d),
                "/api/stop": lambda d: self.handle_api_stop(d),
                "/api/stop_all": lambda d: self.handle_api_stop_all(),
                "/api/start_all": lambda d: self.handle_api_start_all(d),
                "/api/config": lambda d: self.handle_api_config_post(d),
                "/api/config/raw": lambda d: self.handle_api_config_raw_post(d),
                "/api/mcp": lambda d: self.handle_api_mcp_control(d),
                "/api/restart": lambda d: self.handle_api_restart(),
                "/api/models": lambda d: self.handle_api_models_post(d),
                "/api/models/import": lambda d: self.handle_api_models_import_post(d),
                "/api/benchmark": lambda d: self.handle_api_benchmark(d),
            }
            handler = handler_map.get(path)
            if handler:
                handler(data)
        else:
            self.send_error_response(404, "Endpoint not found")

    # ─── Static file serving ─────────────────────────────────────────────
    def serve_static(self, path):
        if path == "/":
            path = "/index.html"

        real_static = os.path.realpath(STATIC_DIR)
        local_path = os.path.realpath(os.path.join(real_static, path.lstrip("/")))
        try:
            contained = os.path.commonpath([real_static, local_path]) == real_static
        except ValueError:
            contained = False
        if not contained:
            self.send_error_response(403, "Forbidden")
            return
        if not os.path.exists(local_path) or os.path.isdir(local_path):
            self.send_error_response(404, f"File {path} not found")
            return

        ext = os.path.splitext(local_path)[1].lower()
        mime_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
        }
        content_type = mime_types.get(ext, "application/octet-stream")

        try:
            with open(local_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error_response(500, f"Error serving file: {str(e)}")

    # ─── JSON helpers ────────────────────────────────────────────────────
    def send_json_response(self, data, code=200):
        response_bytes = json.dumps(data).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    def send_error_response(self, code, message, extra=None):
        response_bytes = json.dumps({"error": message, **(extra or {})}).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    # ─── Shared helpers (extracted from duplicated code) ─────────────────

    @staticmethod
    def _build_cmd(model_cfg, binary_path, data_dir, port, master_port=None):
        """Build the command-line list for launching a model."""
        mp = master_port if master_port is not None else port
        model_path = os.path.join(os.path.expanduser(data_dir), model_cfg["filename"])

        n_parallel = model_cfg.get("nParallel", DEFAULT_RUNTIME_PARAMS["nParallel"])
        n_gpu_layers = model_cfg.get("nGpuLayers", DEFAULT_RUNTIME_PARAMS["nGpuLayers"])
        ctx_size = model_cfg.get("ctxSize", DEFAULT_RUNTIME_PARAMS["ctxSize"])
        raw_devices = model_cfg.get("devices")
        devices_list = [str(d) for d in raw_devices if d] if isinstance(raw_devices, list) else ["CPU0"]
        device_str = ",".join(devices_list) if devices_list else "CPU0"

        try:
            from config import _CONFIG as _live_cfg
        except Exception:
            _live_cfg = {}
        upstream_host = (_live_cfg or {}).get("upstreamHost") or (
            "127.0.0.1" if (_live_cfg or {}).get("openAiApiKey") else "0.0.0.0"
        )

        cmd_args = [
            binary_path,
            "--model", model_path,
            "--device", device_str,
            "-ngl", str(n_gpu_layers),
            "--ctx-size", str(ctx_size),
            "-np", str(n_parallel),
            "--port", str(port),
            "--host", str(upstream_host),
        ]

        # ── KV-cache quantization (per-model kvQuant: f16 | q8_0 | q4_0) ──
        raw_extra = model_cfg.get("extraArgs")
        extra_args = [str(a) for a in raw_extra] if isinstance(raw_extra, list) else []
        extra_has_ctk = any(a in ("--cache-type-k", "-ctk") for a in extra_args)
        extra_has_fa = any(a in ("--flash-attn", "-fa") for a in extra_args)

        kv_quant = (model_cfg.get("kvQuant") or "").strip().lower()
        if not extra_has_ctk and kv_quant in ("q8_0", "q4_0", "q8_1", "q5_0", "q5_1", "bf16", "f16"):
            if kv_quant != "f16":
                cmd_args.extend([
                    "--cache-type-k", kv_quant,
                    "--cache-type-v", kv_quant,
                ])

        # ── Flash attention (per-model flashAttention: bool) ──
        if not extra_has_fa and model_cfg.get("flashAttention"):
            cmd_args.extend(["--flash-attn", "on"])

        # ── Speculative decoding: draft model + draft GPU layers ──
        draft = model_cfg.get("draftModel")
        if draft:
            expanded_draft = os.path.expanduser(str(draft).strip())
            if os.path.isabs(expanded_draft):
                draft_path = expanded_draft
            else:
                draft_path = os.path.join(
                    os.path.expanduser(data_dir), expanded_draft)
            if os.path.isfile(draft_path):
                cmd_args.extend(["--model-draft", draft_path])
                ngld = model_cfg.get("draftGpuLayers")
                if ngld is not None:
                    try:
                        cmd_args.extend(["--gpu-layers-draft", str(int(ngld))])
                    except (TypeError, ValueError):
                        pass
            else:
                print(f"[start] Warning: draft model not found at {draft_path} "
                      f"(skipping speculative decoding)")

        mmproj_val = model_cfg.get("mmproj")
        if mmproj_val and str(mmproj_val).strip():
            mmproj_path = os.path.join(os.path.expanduser(data_dir), str(mmproj_val).strip())
            cmd_args.extend(["--mmproj", mmproj_path])

        if extra_args:
            cmd_args.extend(extra_args)

        return cmd_args, model_path

    @staticmethod
    def _wait_for_port_free(port, timeout=10):
        """Block until *port* is no longer bound, up to *timeout* seconds."""
        for _ in range(timeout * 2):  # 0.5 s steps
            _sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                _sock.settimeout(1)
                _result = _sock.connect_ex(('127.0.0.1', int(port)))
                if _result != 0:
                    return
            finally:
                _sock.close()
            time.sleep(0.5)
        print(f"[port] Port {port} still in use after {timeout}s, proceeding anyway")

    def _spawn_model(self, model_id, target_model, binary_path, data_dir, port,
                     is_single_port):
        """Spawn a single model process.

        Returns the Popen proc and log file handle on success. On failure it sends a
        JSON error and returns (None, None); a process that launched but could not be
        registered is killed so it never runs unmanaged.
        """
        from process import (
            _log_handles, _log_lock, _proc_lock, _active_processes_lock,
            _model_processes, _active_processes, get_process_env,
            read_last_lines,
        )

        cmd_args, model_path = self._build_cmd(
            target_model, binary_path, data_dir, port,
        )
        cmd_str = " ".join(cmd_args)
        print(f"[start] Model {model_id}: {cmd_str}")

        if not os.path.exists(model_path):
            self.send_error_response(400, f"Model file not found: {model_path}")
            return None, None

        running = self._get_running_servers()
        if port in running:
            self.send_error_response(400, f"Port {port} is already in use")
            return None, None

        def _forget():
            with _log_lock:
                handle = _log_handles.pop(model_id, None)
            if handle:
                try:
                    handle.close()
                except OSError:
                    pass
            with _proc_lock:
                _model_processes.pop(model_id, None)
                with _active_processes_lock:
                    _active_processes.discard(model_id)

        proc = None
        try:
            log_dir = os.path.dirname(target_model["logPath"])
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

            log_file = open(target_model["logPath"], "w", buffering=1)
            with _log_lock:
                old_handle = _log_handles.get(model_id)
                _log_handles[model_id] = log_file
            if old_handle:
                try:
                    old_handle.close()
                except OSError:
                    pass

            proc_kwargs = {
                "stdout": log_file,
                "stderr": subprocess.STDOUT,
                "env": get_process_env(binary_path),
            }
            if not IS_WINDOWS:
                proc_kwargs["start_new_session"] = True

            proc = subprocess.Popen(cmd_args, **proc_kwargs)

            time.sleep(0.5)
            if proc.poll() is not None:
                _forget()
                tail = read_last_lines(target_model["logPath"], 8).strip()
                self.send_error_response(
                    500,
                    f"Process died immediately (exit code {proc.returncode}). "
                    f"Last log lines: {tail}",
                )
                return None, None

            with _proc_lock:
                _model_processes[model_id] = proc
                with _active_processes_lock:
                    _active_processes.add(model_id)

            from process import touch_model_activity
            touch_model_activity(model_id, port, proc.pid)

            return proc, log_file
        except Exception as e:
            if proc is not None:
                self._stop_owned_process(proc)
            _forget()
            self.send_error_response(500, f"Failed to spawn model: {str(e)}")
            return None, None

    @staticmethod
    def _stop_owned_process(proc):
        """Terminate and reap a process we just launched (its group on POSIX, since it has its own session)."""
        if proc.poll() is not None:
            return
        try:
            if IS_WINDOWS:
                proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)

    @staticmethod
    def _get_running_servers():
        """Lazy import + call to process.get_running_servers."""
        from process import get_running_servers
        return get_running_servers()

    # ─── API Handlers ────────────────────────────────────────────────────

    def handle_api_config_get(self):
        from config import (
            _CONFIG, get_global_mode, get_ws_port, get_mcp_port,
            detect_llama_server_binary, detect_llama_server_candidates,
        )
        detected_binaries = detect_llama_server_candidates()
        detected_binary = detected_binaries[0] if detected_binaries else ""
        binary_path = _CONFIG.get("binaryPath") or detected_binary or self._default_binary_path()
        data_dir = _CONFIG.get("dataDir", "~/models")
        expanded_data_dir = os.path.expanduser(data_dir)
        try:
            data_dir_models = sorted(os.listdir(expanded_data_dir)) if os.path.isdir(expanded_data_dir) else []
        except OSError:
            data_dir_models = []

        self.send_json_response({
            "mode": get_global_mode(),
            "modes": ["single_port", "multi_port"],
            "appName": _CONFIG.get("appName", "llamashift"),
            "serviceName": _CONFIG.get("serviceName", "llamashift"),
            "masterPort": _CONFIG.get("masterPort", 9000),
            "wsPort": get_ws_port(),
            "mcpPort": get_mcp_port(),
            "managementAuthRequired": bool(_CONFIG.get("managementApiKey")),
            "binaryPath": binary_path,
            "binaryExists": os.path.isfile(binary_path)
                            and os.access(binary_path, os.X_OK),
            "detectedBinary": detected_binary,
            "detectedBinaries": detected_binaries,
            "dataDir": data_dir,
            "dataDirExists": os.path.isdir(expanded_data_dir),
            "dataDirModels": data_dir_models,
            "runtimeEnv": RUNTIME_ENV,
            "hasSystemd": HAS_SYSTEMD,
            "isDocker": IS_DOCKER,
            "isWindows": IS_WINDOWS,
        })

    def handle_api_config_post(self, data):
        from config import save_mode, get_global_mode
        new_mode = data.get("mode")
        valid_modes = ["single_port", "multi_port"]

        if not new_mode or new_mode not in valid_modes:
            self.send_error_response(
                400, f"Invalid mode. Must be one of: {', '.join(valid_modes)}")
            return

        old_mode = get_global_mode()
        save_mode(new_mode)
        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass

        from process import get_running_servers
        running = get_running_servers()
        if running:
            self.send_json_response({
                "success": True,
                "mode": new_mode,
                "warning": (f"Mode changed from {old_mode} to {new_mode}, "
                            f"but {len(running)} model(s) are still running."),
            })
        else:
            self.send_json_response({
                "success": True,
                "mode": new_mode,
                "message": f"Mode switched from {old_mode} to {new_mode}",
            })

    def handle_api_config_raw_get(self):
        config_path = os.path.abspath(CONFIG_FILE)
        if not os.path.exists(config_path):
            self.send_error_response(404, f"Configuration file {CONFIG_FILE} not found")
            return
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.send_json_response({"success": True, "content": content})
        except Exception as e:
            self.send_error_response(500, f"Failed to read config file: {str(e)}")

    def handle_api_config_raw_post(self, data):
        import shutil
        from config import reload_config

        raw_content = None
        parsed_config = None

        if isinstance(data, dict) and "content" in data and isinstance(data["content"], str):
            raw_content = data["content"]
            try:
                parsed_config = json.loads(raw_content)
            except json.JSONDecodeError as e:
                self.send_error_response(
                    400,
                    f"JSON syntax error at line {e.lineno}, column {e.colno}: {e.msg}",
                    extra={"line": e.lineno, "column": e.colno}
                )
                return
        elif isinstance(data, dict):
            parsed_config = data
            raw_content = json.dumps(data, indent=4)
        elif isinstance(data, str):
            raw_content = data
            try:
                parsed_config = json.loads(raw_content)
            except json.JSONDecodeError as e:
                self.send_error_response(
                    400,
                    f"JSON syntax error at line {e.lineno}, column {e.colno}: {e.msg}",
                    extra={"line": e.lineno, "column": e.colno}
                )
                return
        else:
            self.send_error_response(400, "Invalid payload. Expected JSON object or {'content': '...'}")
            return

        if not isinstance(parsed_config, dict):
            self.send_error_response(400, "Configuration root must be a JSON object")
            return
        if not parsed_config:
            self.send_error_response(400, "Configuration cannot be empty")
            return
        if "models" in parsed_config and not isinstance(parsed_config["models"], dict):
            self.send_error_response(400, "Configuration 'models' field must be an object")
            return
        if "appName" in parsed_config:
            app_name = str(parsed_config["appName"] or "")
            if not app_name or app_name in (".", "..") or not re.match(r"^[a-zA-Z0-9._-]+$", app_name):
                self.send_error_response(400, "Configuration 'appName' contains invalid characters")
                return

        config_path = os.path.abspath(CONFIG_FILE)
        config_bak = config_path + ".bak"
        config_tmp = None

        from config import _config_lock
        try:
            with _config_lock:
                parent_dir = os.path.dirname(config_path) or "."
                os.makedirs(parent_dir, exist_ok=True)
                if os.path.exists(config_path):
                    shutil.copy2(config_path, config_bak)

                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=parent_dir,
                    prefix=".config.json.", suffix=".tmp", delete=False,
                ) as f:
                    config_tmp = f.name
                    f.write(raw_content)
                    if not raw_content.endswith("\n"):
                        f.write("\n")
                    f.flush()
                    os.fsync(f.fileno())

                os.replace(config_tmp, config_path)
                config_tmp = None
            reload_config()

            self.send_json_response({
                "success": True,
                "message": "Configuration saved and applied successfully"
            })
        except Exception as e:
            if config_tmp and os.path.exists(config_tmp):
                try:
                    os.remove(config_tmp)
                except OSError:
                    pass
            self.send_error_response(500, f"Failed to save configuration: {str(e)}")

    def handle_api_active(self):
        """GET /api/active - return only currently running models with their endpoints.

        Designed for external apps (e.g. IDE extensions, scripts, companion UIs) to
        discover which models are live and which endpoint to route requests to.

        Response shape:
        {
            "active": [
                {
                    "id": "qwen36",
                    "name": "Qwen 3.6 35B A3B Vision",
                    "gpu": "GPU 0",
                    "port": 9000,
                    "endpoint": "http://localhost:9000/v1",
                    "dedicated": false,
                    "pid": 13427,
                    "uptime": "00:05"
                },
                ...
            ]
        }
        """
        from config import get_global_mode, MODELS, _CONFIG
        from process import (
            get_running_servers, get_process_stats, get_process_cmdline,
            _process_matches_model, _cleanup_stale_tracked_processes,
        )

        mode = get_global_mode()
        _cleanup_stale_tracked_processes()
        running = get_running_servers()
        master_port = _CONFIG.get("masterPort", 9000)

        active = []
        for model_id, cfg in MODELS.items():
            is_running = False
            pid = None

            if mode == "single_port" and not cfg.get("dedicated"):
                # Shared model: only reachable via the master port.
                effective_port = master_port
                current_pid = running.get(master_port, {}).get("pid")
                if current_pid:
                    cmdline = get_process_cmdline(current_pid)
                    filename = cfg.get("filename", "")
                    from process import _cmdline_matches_model_file
                    if filename and _cmdline_matches_model_file(cmdline, filename):
                        is_running = True
                        pid = current_pid
            else:
                effective_port = cfg.get("port", master_port)
                if effective_port in running:
                    candidate_pid = running[effective_port]["pid"]
                    cmdline = get_process_cmdline(candidate_pid)
                    is_running = _process_matches_model(cmdline, cfg, model_id, expected_port=effective_port)
                    pid = candidate_pid if is_running else None

            if not is_running:
                continue

            stats = get_process_stats(pid)
            from process import get_model_context_stats
            context_stats = get_model_context_stats(effective_port, cfg.get("ctxSize"))
            if context_stats.get("is_processing"):
                from process import touch_model_activity
                touch_model_activity(model_id, effective_port, pid)
            active.append({
                "id":        model_id,
                "name":      cfg.get("name", model_id),
                "gpu":       cfg.get("gpu", ""),
                "devices":   cfg.get("devices", []),
                "port":      effective_port,
                "endpoint":  f"http://localhost:{effective_port}/v1",
                "dedicated": cfg.get("dedicated", False),
                "pid":       pid,
                "cpu":       stats["cpu"],
                "memory":    stats["mem"],
                "uptime":    stats["uptime"],
                "context":   context_stats,
            })

        self.send_json_response({"active": active})

    def handle_api_status(self):
        from config import get_global_mode, MODELS, _CONFIG
        from process import (
            get_running_servers, get_host_stats, get_process_stats,
            get_process_cmdline, _process_matches_model,
            _cleanup_stale_tracked_processes, _mcp_process, _mcp_lock,
            get_model_context_stats,
        )

        mode = get_global_mode()
        _cleanup_stale_tracked_processes()
        running = get_running_servers()
        host_stats = get_host_stats()

        status_list = []
        for model_id, cfg in MODELS.items():
            port = cfg["port"]
            is_running = False
            pid = None

            if mode == "single_port" and not cfg.get("dedicated"):
                master_port = _CONFIG.get("masterPort", 9000)
                current_pid = running.get(master_port, {}).get("pid")
                if current_pid:
                    cmdline = get_process_cmdline(current_pid)
                    filename = cfg.get("filename", "")
                    from process import _cmdline_matches_model_file
                    if filename and _cmdline_matches_model_file(cmdline, filename):
                        is_running = True
                        pid = current_pid
            else:
                if port in running:
                    candidate_pid = running[port]["pid"]
                    cmdline = get_process_cmdline(candidate_pid)
                    is_running = _process_matches_model(cmdline, cfg, model_id, expected_port=port)
                    pid = candidate_pid if is_running else None

            stats = {"cpu": 0.0, "mem": 0.0, "uptime": "Unknown"}
            shared = mode == "single_port" and not cfg.get("dedicated")
            eff_port = _CONFIG.get("masterPort", 9000) if shared else port
            context_stats = {"used": 0, "total": cfg.get("ctxSize", 0), "pct": 0.0}
            if is_running:
                stats = get_process_stats(pid)
                context_stats = get_model_context_stats(eff_port, cfg.get("ctxSize"))
                if context_stats.get("is_processing"):
                    from process import touch_model_activity
                    touch_model_activity(model_id, eff_port, pid)

            last_bench = None
            try:
                import benchmark
                last_bench = benchmark.get_latest_benchmark(model_id)
            except Exception:
                last_bench = None

            status_list.append({
                **cfg,
                "effectivePort": eff_port,
                "status": "running" if is_running else "stopped",
                "pid": pid,
                "cpu": stats["cpu"],
                "memory": stats["mem"],
                "uptime": stats["uptime"],
                "context": context_stats,
                "lastBenchmark": last_bench,
            })

        mcp_running = False
        mcp_pid = None
        with _mcp_lock:
            if _mcp_process and _mcp_process.poll() is None:
                mcp_running = True
                mcp_pid = _mcp_process.pid

        self.send_json_response({
            "mode": mode,
            "masterPort": _CONFIG.get("masterPort", 9000),
            "models": status_list,
            "host": host_stats,
            "mcp": {
                "status": "running" if mcp_running else "stopped",
                "pid": mcp_pid,
            },
        })

    def handle_api_gpu(self):
        from process import get_gpu_telemetry
        try:
            telemetry = get_gpu_telemetry()
        except Exception as e:
            print(f"[gpu] telemetry failed: {e}")
            telemetry = None
        self.send_json_response(telemetry if isinstance(telemetry, dict) else {"nvidia": None, "amd": None})

    def handle_api_devices(self):
        from process import get_available_devices
        devices = get_available_devices()
        self.send_json_response(devices)

    def handle_api_templates(self):
        from config import MODEL_TEMPLATES
        self.send_json_response({"templates": MODEL_TEMPLATES})

    def handle_api_logs(self, query):
        from config import MODELS
        model_id = query.get("model", [None])[0]
        try:
            lines_count = int(query.get("lines", [100])[0])
        except (ValueError, TypeError):
            self.send_error_response(400, "Invalid 'lines' parameter; must be an integer")
            return
        lines_count = max(1, min(lines_count, 5000))

        if not model_id or model_id not in MODELS:
            self.send_error_response(400,
                                     "Invalid or missing 'model' parameter")
            return

        config = MODELS[model_id]
        from process import read_last_lines
        logs = read_last_lines(config["logPath"], lines_count)

        self.send_json_response({"model": model_id, "logs": logs})

    def handle_api_mcp_status(self):
        from process import _mcp_process, _mcp_lock

        mcp_running = False
        mcp_pid = None
        with _mcp_lock:
            if _mcp_process and _mcp_process.poll() is None:
                mcp_running = True
                mcp_pid = _mcp_process.pid

        self.send_json_response({
            "status": "running" if mcp_running else "stopped",
            "pid": mcp_pid,
        })

    def handle_api_mcp_control(self, data):
        action = data.get("action")
        if not action:
            self.send_error_response(400, "Missing 'action' parameter")
            return

        if action == "start":
            from process import start_mcp_server
            if start_mcp_server():
                self.send_json_response(
                    {"success": True, "message": "MCP server started"})
            else:
                self.send_error_response(500, "Failed to start MCP server")
        elif action == "stop":
            from process import stop_mcp_server
            stop_mcp_server()
            self.send_json_response(
                {"success": True, "message": "MCP server stopped"})
        else:
            self.send_error_response(400, "Invalid action. Use 'start' or 'stop'")

    def handle_api_version(self):
        """Release and management-API versions; clients check apiVersion for compatibility."""
        self.send_json_response({"version": __version__, "apiVersion": API_VERSION})

    def handle_api_health(self):
        if is_server_ready():
            self.send_json_response({
                "status": "ok",
                "message": "LlamaShift server is running",
                "version": __version__,
                "apiVersion": API_VERSION,
            })
        else:
            self.send_json_response({
                "status": "starting",
                "message": "Server is initializing",
                "error": "Server starting",
                "version": __version__,
                "apiVersion": API_VERSION,
            }, code=503)

    # ─── Model lifecycle handlers ────────────────────────────────────────

    @staticmethod
    def _predict_outgoing_ids(mode, target_model, running):
        """Ids of the running models a start of *target_model* will stop (matched by filename)."""
        from config import MODELS, _CONFIG
        from process import get_process_cmdline

        master_port = _CONFIG.get("masterPort", 9000)
        if mode == "single_port":
            if target_model.get("dedicated", False):
                ports = [target_model.get("port", master_port)]
            else:
                ports = [p for p in running
                         if not any(m.get("dedicated") and m.get("port") == p for m in MODELS.values())]
        else:
            ports = [target_model["port"]]

        ids = []
        for p in ports:
            if p not in running:
                continue
            cmdline = get_process_cmdline(running[p]["pid"])
            from process import _cmdline_matches_model_file
            for mid, cfg in MODELS.items():
                fname = cfg.get("filename", "")
                if fname and _cmdline_matches_model_file(cmdline, fname):
                    ids.append(mid)
                    break
        return ids

    @staticmethod
    def _vram_check(model_id, target_model, outgoing_ids):
        """Estimate whether the model fits once the outgoing models stop; never raises.

        Returns (warnings, details). Telemetry or estimator failures yield no warnings,
        so they can never block a start.
        """
        try:
            import vram
            from config import MODELS, _CONFIG
            from process import get_free_vram_mib

            data_dir = _CONFIG.get("dataDir", "~/models")
            cfg = dict(target_model)
            cfg.setdefault("dataDir", data_dir)

            try:
                free = get_free_vram_mib(cfg)
            except TypeError:
                free = get_free_vram_mib()
            if not free:
                return [], {}

            target_gpu = str(cfg.get("gpu", "")).lower()
            target_devices = [str(d).lower() for d in cfg.get("devices", [])]
            target_bin = str(cfg.get("binaryPath", "")).lower()
            target_vendor = "nvidia" if ("nvidia" in target_gpu or "rtx" in target_gpu or any("cuda" in d for d in target_devices) or "cuda" in target_bin) else (
                "amd" if ("amd" in target_gpu or "radeon" in target_gpu or any("rocm" in d or "hip" in d for d in target_devices) or "rocm" in target_bin) else None
            )

            outgoing = 0.0
            for mid in outgoing_ids:
                try:
                    ocfg = dict(MODELS[mid])
                    ocfg.setdefault("dataDir", data_dir)
                    if target_vendor:
                        ogpu = str(ocfg.get("gpu", "")).lower()
                        odev = [str(d).lower() for d in ocfg.get("devices", [])]
                        obin = str(ocfg.get("binaryPath", "")).lower()
                        ovendor = "nvidia" if ("nvidia" in ogpu or "rtx" in ogpu or any("cuda" in d for d in odev) or "cuda" in obin) else (
                            "amd" if ("amd" in ogpu or "radeon" in ogpu or any("rocm" in d or "hip" in d for d in odev) or "rocm" in obin) else None
                        )
                        if ovendor and ovendor != target_vendor:
                            continue
                    outgoing += vram.estimate_vram_usage(ocfg)["total_mib"]
                except Exception:
                    pass
            result = vram.fit_warnings(model_id, cfg, free, outgoing)
            return result["warnings"], result
        except Exception as e:
            print(f"[vram] Fit check skipped for {model_id}: {e}")
            return [], {}

    def handle_api_start(self, data):
        """POST /api/start: swap in a model; swap marks are released once the new model is healthy."""
        from process import end_swap
        swap_tokens = {}
        handoff = []
        try:
            self._start_model(data, swap_tokens, handoff)
        finally:
            if not handoff:
                for p, tok in swap_tokens.items():
                    end_swap(p, tok)

    def _start_model(self, data, swap_tokens, handoff):
        from config import MODELS, _CONFIG, get_global_mode
        from process import (
            _cleanup_stale_tracked_processes, _model_processes, _proc_lock,
            _active_processes, _active_processes_lock,
            _log_handles, _log_lock, begin_swap, drain_and_kill,
            end_swap_when_healthy, clear_model_activity,
        )

        def kill_for_swap(swap_port, pid):
            swap_tokens[swap_port] = begin_swap(swap_port, model_id, restart)
            return drain_and_kill(swap_port, pid, model_id, restart)

        model_id = data.get("model")
        if not model_id or model_id not in MODELS:
            self.send_error_response(400,
                                     "Invalid or missing 'model' parameter")
            return

        mode = get_global_mode()
        target_model = MODELS[model_id]
        stopped_some = []

        binary_path = target_model.get("binaryPath") or _CONFIG.get("binaryPath") or self._default_binary_path()
        data_dir = _CONFIG.get("dataDir", "~/models")

        # Validate before stopping anything, so a bad request never kills the running model
        if not os.path.isfile(binary_path):
            self.send_error_response(
                400,
                f"Binary not found: {binary_path}. Please check config.json "
                f"'binaryPath' or build llama.cpp.")
            return
        if not os.access(binary_path, os.X_OK):
            self.send_error_response(
                400,
                f"Binary not executable: {binary_path}. "
                f"Run: chmod +x {binary_path}")
            return
        model_path = os.path.join(os.path.expanduser(data_dir), target_model["filename"])
        if not os.path.exists(model_path):
            self.send_error_response(400, f"Model file not found: {model_path}")
            return

        master_port = int(_CONFIG.get("masterPort", 9000))
        is_dedicated = bool(target_model.get("dedicated", False))
        lock_port = int(target_model.get("port", master_port)) if (mode != "single_port" or is_dedicated) else master_port

        with proxy.get_port_lock(lock_port):
            pre_running = self._get_running_servers()
            outgoing_ids = self._predict_outgoing_ids(mode, target_model, pre_running)
            restart = model_id in outgoing_ids
            warnings, vram_info = self._vram_check(model_id, target_model, outgoing_ids)
            if warnings:
                print(f"[vram] {' '.join(warnings)}")
                if _CONFIG.get("strictVram", False) and not data.get("force", False):
                    self.send_error_response(
                        409,
                        warnings[0] + " Send \"force\": true to start anyway, or set strictVram to false.",
                        extra={"warnings": warnings, **vram_info},
                    )
                    return

            if mode == "single_port":
                target_port = lock_port
                _cleanup_stale_tracked_processes()
                running = self._get_running_servers()

                if is_dedicated:
                    if target_port in running:
                        existing_pid = running[target_port]["pid"]
                        if kill_for_swap(target_port, existing_pid):
                            with _proc_lock:
                                for mid, p in list(_model_processes.items()):
                                    try:
                                        if p.pid == existing_pid:
                                            if mid not in stopped_some:
                                                stopped_some.append(mid)
                                            _model_processes.pop(mid, None)
                                            with _active_processes_lock:
                                                _active_processes.discard(mid)
                                            clear_model_activity(mid)
                                    except Exception:
                                        pass
                    ports_to_wait = [target_port]
                else:
                    for _port, _info in list(running.items()):
                        is_other_dedicated = any(
                            mcfg.get("dedicated") and mcfg.get("port") == _port
                            for mcfg in MODELS.values()
                        )
                        if is_other_dedicated:
                            continue  # preserve dedicated models on other GPUs

                        existing_pid = _info["pid"]
                        if kill_for_swap(_port, existing_pid):
                            with _proc_lock:
                                for mid, p in list(_model_processes.items()):
                                    try:
                                        if p.pid == existing_pid:
                                            if mid not in stopped_some:
                                                stopped_some.append(mid)
                                            _model_processes.pop(mid, None)
                                            with _active_processes_lock:
                                                _active_processes.discard(mid)
                                            clear_model_activity(mid)
                                    except Exception:
                                        pass
                    ports_to_wait = [
                        p for p in running.keys()
                        if not any(m.get("dedicated") and m.get("port") == p for m in MODELS.values())
                    ]

                if ports_to_wait:
                    for p in ports_to_wait:
                        self._wait_for_port_free(p)

                if not is_dedicated:
                    with _proc_lock:
                        for mid in list(_model_processes.keys()):
                            if not MODELS.get(mid, {}).get("dedicated"):
                                _model_processes.pop(mid, None)
                                with _active_processes_lock:
                                    _active_processes.discard(mid)
                                clear_model_activity(mid)
                    with _log_lock:
                        for mid in list(_log_handles.keys()):
                            if not MODELS.get(mid, {}).get("dedicated"):
                                handle = _log_handles.pop(mid, None)
                                if handle:
                                    try:
                                        handle.close()
                                    except OSError:
                                        pass

                port = target_port
            else:
                running = self._get_running_servers()
                port = target_model["port"]
                if port in running:
                    pid = running[port]["pid"]
                    owner_id = model_id
                    for other_id, other_cfg in MODELS.items():
                        if other_cfg.get("port") == port:
                            owner_id = other_id
                            break
                    if kill_for_swap(port, pid):
                        stopped_some.append(owner_id)
                        with _proc_lock:
                            _model_processes.pop(owner_id, None)
                            with _active_processes_lock:
                                _active_processes.discard(owner_id)
                        clear_model_activity(owner_id)

            if stopped_some:
                self._wait_for_port_free(port)

            proc, _ = self._spawn_model(model_id, target_model, binary_path,
                                        data_dir, port, mode == "single_port")
            if proc is None:
                return

            if swap_tokens:
                end_swap_when_healthy(
                    list(swap_tokens.keys()),
                    port,
                    int(_CONFIG.get("coldStartTimeoutSeconds", 120)),
                    proc=proc,
                    tokens=dict(swap_tokens),
                )
                handoff.append(True)

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass

        self.send_json_response({
            "success": True,
            "message": f"Starting {target_model['name']}...",
            "stopped": stopped_some,
            "warnings": warnings,
        })

    def handle_api_stop(self, data):
        from config import MODELS, _CONFIG, get_global_mode
        from process import (
            get_running_servers, kill_process, _model_processes, _proc_lock,
            _active_processes, _active_processes_lock, _log_handles, _log_lock,
        )

        model_id = data.get("model")
        if not model_id or model_id not in MODELS:
            self.send_error_response(400,
                                     "Invalid or missing 'model' parameter")
            return

        mode = get_global_mode()
        target_model = MODELS[model_id]
        running = self._get_running_servers()

        if mode == "single_port":
            if target_model.get("dedicated"):
                port = target_model.get("port", 9000)
                if port not in running:
                    self.send_json_response(
                        {"success": True,
                         "message": f"Model {model_id} was already stopped."})
                    return
                pid = running[port]["pid"]
            else:
                master_port = _CONFIG.get("masterPort", 9000)
                if master_port in running:
                    pid = running[master_port]["pid"]
                else:
                    non_ded_pids = [info["pid"] for p, info in running.items() if not any(m.get("dedicated") and m.get("port") == p for m in MODELS.values())]
                    if not non_ded_pids:
                        self.send_json_response(
                            {"success": True,
                             "message": "No switched model is currently running."})
                        return
                    pid = non_ded_pids[0]
        else:
            port = target_model["port"]
            if port not in running:
                self.send_json_response(
                    {"success": True,
                     "message": f"Model {model_id} was already stopped."})
                return
            pid = running[port]["pid"]

        if kill_process(pid):
            from process import clear_model_activity
            clear_model_activity(model_id)
            actual_model_id = None
            with _log_lock:
                if mode == "single_port":
                    with _proc_lock:
                        for mid, proc in list(_model_processes.items()):
                            try:
                                if proc.pid == pid:
                                    actual_model_id = mid
                                    _model_processes.pop(mid, None)
                                    with _active_processes_lock:
                                        _active_processes.discard(mid)
                                    clear_model_activity(mid)
                                    break
                            except Exception:
                                pass
                    log_handle = _log_handles.pop(
                        actual_model_id or model_id, None)
                    with _proc_lock:
                        _model_processes.pop(model_id, None)
                        with _active_processes_lock:
                            _active_processes.discard(model_id)
                else:
                    log_handle = _log_handles.pop(model_id, None)
                    with _proc_lock:
                        _model_processes.pop(model_id, None)
                        with _active_processes_lock:
                            _active_processes.discard(model_id)
                if log_handle:
                    try:
                        log_handle.close()
                    except OSError:
                        pass
            try:
                import telemetry
                telemetry.schedule_immediate_telemetry()
            except Exception:
                pass
            self.send_json_response({
                "success": True,
                "message": f"Stopped model {actual_model_id or model_id}.",
                "stopped_model": actual_model_id or model_id,
            })
        else:
            self.send_error_response(500, f"Failed to stop model {model_id}.")

    def handle_api_stop_all(self):
        from config import MODELS
        from process import (
            kill_process, _model_processes, _proc_lock,
            _active_processes, _active_processes_lock,
            _close_all_log_handles, _cleanup_stale_tracked_processes,
            clear_model_activity,
        )

        running = self._get_running_servers()
        stopped_pids = []

        for port, info in running.items():
            pid = info["pid"]
            if kill_process(pid):
                stopped_pids.append(pid)

        # Clean up all tracking and close all log handles BEFORE responding
        _close_all_log_handles()
        with _proc_lock:
            _model_processes.clear()
        with _active_processes_lock:
            _active_processes.clear()
        _cleanup_stale_tracked_processes()
        for mid in MODELS:
            clear_model_activity(mid)

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass

        self.send_json_response({
            "success": True,
            "message": f"Terminated {len(stopped_pids)} llama-server instances.",
            "stopped_pids": stopped_pids,
        })

    def handle_api_start_all(self, data):
        from config import MODELS, _CONFIG, get_global_mode
        from process import (
            _model_processes, _proc_lock, _active_processes,
            _active_processes_lock, _log_handles, _log_lock,
            touch_model_activity,
        )

        mode = get_global_mode()
        force = data.get("force", False)

        if mode != "multi_port" and not force:
            self.send_error_response(
                400,
                "Start All is only available in Multi Port mode. "
                "Toggle to Multi Port or set force=true.")
            return

        started = []
        failed = []

        default_binary = _CONFIG.get("binaryPath") or self._default_binary_path()
        data_dir = _CONFIG.get("dataDir", "~/models")
        running = self._get_running_servers()

        for model_id, cfg in MODELS.items():
            port = cfg["port"]
            if port in running:
                continue

            model_binary = cfg.get("binaryPath") or default_binary
            if not os.path.isfile(model_binary) or not os.access(model_binary, os.X_OK):
                failed.append(
                    {"model": model_id,
                     "reason": f"Binary not found or not executable: {model_binary}"})
                continue

            model_path = os.path.join(
                os.path.expanduser(data_dir), cfg["filename"])

            if not os.path.exists(model_path):
                failed.append(
                    {"model": model_id,
                     "reason": f"Model file not found: {model_path}"})
                continue

            cmd_args, _ = self._build_cmd(cfg, model_binary, data_dir, port)

            log_file = None
            try:
                log_dir = os.path.dirname(cfg["logPath"])
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                log_file = open(cfg["logPath"], "w", buffering=1)
                with _log_lock:
                    old_handle = _log_handles.get(model_id)
                    _log_handles[model_id] = log_file
                if old_handle:
                    try:
                        old_handle.close()
                    except OSError:
                        pass

                from process import get_process_env
                proc_kwargs = {
                    "stdout": log_file,
                    "stderr": subprocess.STDOUT,
                    "env": get_process_env(model_binary),
                }
                if not IS_WINDOWS:
                    proc_kwargs["start_new_session"] = True

                proc = subprocess.Popen(cmd_args, **proc_kwargs)
                time.sleep(0.1)
                if proc.poll() is not None:
                    raise RuntimeError(f"Exited immediately with code {proc.returncode}")

                with _proc_lock:
                    _model_processes[model_id] = proc
                    with _active_processes_lock:
                        _active_processes.add(model_id)

                touch_model_activity(model_id, port, proc.pid)
                started.append(model_id)
            except Exception as e:
                failed.append({"model": model_id, "reason": str(e)})
                with _log_lock:
                    if _log_handles.get(model_id) is log_file:
                        _log_handles.pop(model_id, None)
                if log_file is not None:
                    try:
                        log_file.close()
                    except OSError:
                        pass
                with _proc_lock:
                    _model_processes.pop(model_id, None)
                    with _active_processes_lock:
                        _active_processes.discard(model_id)

        self.send_json_response({
            "success": True,
            "started": started,
            "failed": failed,
            "message": (f"Started {len(started)} model(s). "
                        f"{len(failed)} failed." if failed
                        else f"Started {len(started)} model(s)."),
        })

    # ─── Model CRUD handlers ─────────────────────────────────────────────

    def handle_api_models_get(self):
        from config import get_models
        self.send_json_response({"models": get_models()})

    def handle_api_models_post(self, data):
        from config import MODELS, _CONFIG, save_config, _models_lock, invalidate_models_cache
        model_id = data.get("id")
        if not model_id or not re.match(r'^[a-zA-Z0-9_]+$', model_id):
            self.send_error_response(
                400,
                "Invalid model id. Must be alphanumeric/underscore, "
                "e.g. 'qwen3_8b'")
            return
        if model_id in MODELS:
            self.send_error_response(409, f"Model '{model_id}' already exists")
            return

        required = ["name", "filename", "port"]
        for field in required:
            if not data.get(field):
                self.send_error_response(400, f"Missing required field: {field}")
                return

        try:
            port = int(data.get("port", 0))
            ctx_size = int(data.get("ctxSize", DEFAULT_RUNTIME_PARAMS["ctxSize"]))
            n_parallel = int(data.get("nParallel", DEFAULT_RUNTIME_PARAMS["nParallel"]))
            n_gpu_layers = int(data.get("nGpuLayers", DEFAULT_RUNTIME_PARAMS["nGpuLayers"]))
            batch_size = int(data.get("batchSize", DEFAULT_RUNTIME_PARAMS["batchSize"]))
            threads = int(data.get("threads", DEFAULT_RUNTIME_PARAMS["threads"]))
            temperature = float(data.get("temperature", DEFAULT_RUNTIME_PARAMS["temperature"]))
            max_tokens = int(data.get("maxTokens", DEFAULT_RUNTIME_PARAMS["maxTokens"]))
            top_p = float(data.get("topP", DEFAULT_RUNTIME_PARAMS["topP"]))
        except (ValueError, TypeError):
            self.send_error_response(400, "Invalid numeric parameter in model configuration")
            return
        if not (1 <= port <= 65535):
            self.send_error_response(400, "Port must be between 1 and 65535")
            return

        for existing_id, existing_cfg in MODELS.items():
            if existing_cfg.get("port") == port:
                self.send_error_response(
                    409,
                    f"Port {port} is already assigned to model "
                    f"'{existing_id}'")
                return

        new_model = {
            "id": model_id,
            "name": data["name"],
            "desc": data.get("desc", ""),
            "filename": data["filename"],
            "port": port,
            "ctxSize": ctx_size,
            "nParallel": n_parallel,
            "nGpuLayers": n_gpu_layers,
            "batchSize": batch_size,
            "threads": threads,
            "temperature": temperature,
            "maxTokens": max_tokens,
            "topP": top_p,
            "devices": data.get("devices", ["CPU0"]),
            "extraArgs": data.get("extraArgs", []) if isinstance(data.get("extraArgs", []), list) else [],
            "endpoint": f"http://localhost:{port}/v1",
        }
        if data.get("mmproj"):
            new_model["mmproj"] = data["mmproj"]
        if data.get("binaryPath"):
            new_model["binaryPath"] = data["binaryPath"]
        if data.get("gpu"):
            new_model["gpu"] = data["gpu"]
        if data.get("size"):
            new_model["size"] = data["size"]
        if data.get("dedicated") is not None:
            new_model["dedicated"] = bool(data["dedicated"])

        # ── Optional inference knobs (KV-quant, flash-attn, speculative) ──
        kv_quant = str(data.get("kvQuant") or "").strip().lower()
        if kv_quant:
            new_model["kvQuant"] = kv_quant
        if data.get("flashAttention") is not None:
            new_model["flashAttention"] = bool(data["flashAttention"])
        if data.get("draftModel"):
            new_model["draftModel"] = str(data["draftModel"]).strip()
        if data.get("draftGpuLayers") is not None:
            try:
                new_model["draftGpuLayers"] = int(data["draftGpuLayers"])
            except (TypeError, ValueError):
                pass

        with _models_lock:
            _CONFIG["models"][model_id] = new_model
            invalidate_models_cache()
        save_config(_CONFIG)

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass

        self.send_json_response({
            "success": True,
            "model": model_id,
            "config": dict(new_model),
            "message": f"Model '{model_id}' created successfully",
        })

    def handle_api_model_delete(self, model_id, delete_file=False, force=False):
        from config import (
            MODELS, _CONFIG, save_config, _models_lock, invalidate_models_cache,
            get_global_mode,
        )
        from process import (
            _model_processes, _proc_lock, _log_handles, _log_lock,
            get_running_servers, _cleanup_stale_tracked_processes,
            is_llama_server, kill_process,
        )

        if not model_id or model_id not in MODELS:
            self.send_error_response(400,
                                     f"Invalid or missing model id: {model_id}")
            return

        running = self._get_running_servers()
        mode = get_global_mode()
        target_model = MODELS[model_id]
        target_port = target_model.get("port")

        is_running = False
        pid_to_stop = None

        if mode == "multi_port":
            if target_port and target_port in running:
                from process import get_process_cmdline, _process_matches_model
                cand_pid = running[target_port]["pid"]
                cand_cmdline = get_process_cmdline(cand_pid)
                if not cand_cmdline or _process_matches_model(cand_cmdline, target_model, model_id, expected_port=target_port):
                    is_running = True
                    pid_to_stop = cand_pid
        else:
            _cleanup_stale_tracked_processes()
            with _proc_lock:
                for mid, proc in list(_model_processes.items()):
                    if mid == model_id and is_llama_server(proc.pid):
                        is_running = True
                        pid_to_stop = proc.pid
                        break
            if not is_running:
                if target_model.get("dedicated"):
                    if target_port and target_port in running:
                        is_running = True
                        pid_to_stop = running[target_port]["pid"]
                else:
                    master_port = _CONFIG.get("masterPort", 9000)
                    if master_port in running:
                        from process import get_process_cmdline, _cmdline_matches_model_file
                        cand_pid = running[master_port]["pid"]
                        fname = target_model.get("filename", "")
                        if fname and _cmdline_matches_model_file(get_process_cmdline(cand_pid), fname):
                            is_running = True
                            pid_to_stop = cand_pid
                        else:
                            with _proc_lock:
                                for mid, proc in list(_model_processes.items()):
                                    if proc.pid == cand_pid and mid == model_id:
                                        is_running = True
                                        pid_to_stop = proc.pid

        if is_running:
            if not force:
                self.send_error_response(
                    409, f"Model '{model_id}' is currently running. "
                         f"Please stop it first.")
                return
            else:
                if pid_to_stop:
                    kill_process(pid_to_stop)
                from process import clear_model_activity
                clear_model_activity(model_id)

        # Handle optional weight file deletion safely
        file_deleted = False
        filename = target_model.get("filename")
        if delete_file and filename:
            data_dir = os.path.realpath(os.path.expanduser(_CONFIG.get("dataDir", "~/models")))
            if os.path.isabs(filename):
                target_path = os.path.realpath(filename)
                try:
                    in_data_dir = os.path.commonpath([data_dir, target_path]) == data_dir
                except ValueError:
                    in_data_dir = False
                if not in_data_dir and not target_path.lower().endswith(self._ALLOWED_MODEL_EXTS):
                    target_path = None
            else:
                target_path = os.path.realpath(os.path.join(data_dir, filename))
                try:
                    if os.path.commonpath([data_dir, target_path]) != data_dir:
                        target_path = None
                except ValueError:
                    target_path = None

            if target_path and os.path.isfile(target_path):
                try:
                    file_size = os.path.getsize(target_path)
                    os.unlink(target_path)
                    file_deleted = True
                    print(f"[delete] Removed model file {target_path} ({_human_size(file_size)} reclaimed)")
                except Exception as e:
                    print(f"[delete] Failed to delete file {target_path}: {e}")

        with _models_lock:
            if "models" in _CONFIG:
                _CONFIG["models"].pop(model_id, None)
            invalidate_models_cache()
            cfg_snapshot = dict(_CONFIG)
        save_config(cfg_snapshot)

        from process import clear_model_activity, _active_processes, _active_processes_lock
        clear_model_activity(model_id)

        with _proc_lock:
            _model_processes.pop(model_id, None)
            with _active_processes_lock:
                _active_processes.discard(model_id)
        with _log_lock:
            handle = _log_handles.pop(model_id, None)
            if handle:
                try:
                    handle.close()
                except OSError:
                    pass

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass

        self.send_json_response({
            "success": True,
            "model": model_id,
            "file_deleted": file_deleted,
            "message": f"Model '{model_id}' deleted successfully",
        })

    # ─── Model import / export ───────────────────────────────────────────

    def handle_api_models_export(self):
        from config import get_models
        models = get_models()
        self.send_json_response({
            "success": True, "models": models,
            "count": len(models),
            "filename": "llamashift-models-export.json",
        })

    def handle_api_models_import_post(self, data=None):
        try:
            if data is None:
                data, ok = self._read_json_body(
                    path="/api/models/import", allow_empty=False, require_dict=True
                )
                if not ok:
                    return
            self.handle_api_models_import(data)
        except Exception as e:
            self.send_error_response(500, f"Import error: {str(e)}")

    def handle_api_models_import(self, data):
        models = data.get("models")
        if not models or not isinstance(models, dict):
            self.send_error_response(
                400,
                "Missing or invalid 'models' field. "
                "Expected a dict of model configurations.")
            return

        required = ["name", "filename", "port"]
        ports_used = {}
        sanitized_models = {}
        for model_id, model_cfg in models.items():
            if not model_id or not re.match(r"^[a-zA-Z0-9_]+$", str(model_id)):
                self.send_error_response(
                    400,
                    f"Invalid model id '{model_id}'. Must be alphanumeric/underscore.")
                return
            if not isinstance(model_cfg, dict):
                self.send_error_response(
                    400,
                    f"Model '{model_id}': configuration must be an object.")
                return
            for field in required:
                if not model_cfg.get(field):
                    self.send_error_response(
                        400,
                        f"Model '{model_id}': Missing required field '{field}'")
                    return
            try:
                port = int(model_cfg.get("port"))
            except (ValueError, TypeError):
                self.send_error_response(400, f"Model '{model_id}': 'port' must be an integer")
                return
            if not (1 <= port <= 65535):
                self.send_error_response(400, f"Model '{model_id}': 'port' must be between 1 and 65535")
                return
            if port in ports_used:
                self.send_error_response(
                    400,
                    f"Duplicate port {port} found in models "
                    f"'{ports_used[port]}' and '{model_id}'")
                return
            ports_used[port] = model_id
            cleaned = dict(model_cfg)
            cleaned["port"] = port
            cleaned.setdefault("ctxSize", DEFAULT_RUNTIME_PARAMS["ctxSize"])
            sanitized_models[model_id] = cleaned

        from config import _CONFIG, _models_lock, invalidate_models_cache, save_config
        with _models_lock:
            _CONFIG["models"] = sanitized_models
            invalidate_models_cache()
            cfg_snapshot = dict(_CONFIG)
        save_config(cfg_snapshot)

        self.send_json_response({
            "success": True,
            "count": len(sanitized_models),
            "message": f"Successfully imported {len(sanitized_models)} model(s)",
        })

    # ─── PATCH /api/models ───────────────────────────────────────────────

    def handle_api_model_patch(self, data):
        from config import (
            MODELS, _CONFIG, save_config, _models_lock, invalidate_models_cache,
            get_global_mode,
        )
        from process import (
            get_running_servers, kill_process, _model_processes, _proc_lock,
            _active_processes, _active_processes_lock, _log_handles, _log_lock,
        )

        model_id = data.get("model")
        if not model_id or model_id not in MODELS:
            self.send_error_response(
                400, "Invalid or missing 'model' parameter")
            return

        updates = data.get("updates")
        if not updates or not isinstance(updates, dict):
            self.send_error_response(
                400, "Missing or invalid 'updates' object")
            return

        allowed = {
            "ctxSize", "nParallel", "nGpuLayers", "temperature",
            "maxTokens", "topP", "batchSize", "threads", "extraArgs",
            "name", "desc", "devices", "mmproj", "port",
            "binaryPath", "gpu", "dedicated",
            "kvQuant", "flashAttention", "draftModel", "draftGpuLayers",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            self.send_error_response(400, "No valid fields to update")
            return

        if "port" in filtered:
            try:
                new_port = int(filtered["port"])
            except (ValueError, TypeError):
                self.send_error_response(400, "Port must be an integer")
                return
            if not (1 <= new_port <= 65535):
                self.send_error_response(400, "Port must be between 1 and 65535")
                return
            for existing_id, existing_cfg in MODELS.items():
                if existing_id != model_id and existing_cfg.get("port") == new_port:
                    self.send_error_response(
                        409,
                        f"Port {new_port} is already assigned to model '{existing_id}'")
                    return
            filtered["port"] = new_port
            filtered["endpoint"] = f"http://localhost:{new_port}/v1"

        if "binaryPath" in filtered and not str(filtered["binaryPath"] or "").strip():
            filtered["binaryPath"] = ""

        runtime_params = {
            "ctxSize", "nParallel", "nGpuLayers", "batchSize", "threads",
            "extraArgs", "devices", "mmproj", "port", "filename", "binaryPath",
            "kvQuant", "flashAttention", "draftModel", "draftGpuLayers",
            "dedicated",
        }
        requires_restart = bool(runtime_params & set(filtered.keys()))

        old_cfg = dict(MODELS[model_id])
        old_port = old_cfg.get("port")
        old_dedicated = bool(old_cfg.get("dedicated", False))

        was_running = self._model_was_running(
            model_id, old_cfg,
            "PATCH", requires_restart)

        with _models_lock:
            if "binaryPath" in filtered and filtered["binaryPath"] == "":
                _CONFIG["models"][model_id].pop("binaryPath", None)
                filtered.pop("binaryPath")
            _CONFIG["models"][model_id].update(filtered)
            invalidate_models_cache()
            cfg_snapshot = dict(_CONFIG)
        save_config(cfg_snapshot)

        response_data = {
            "success": True,
            "model": model_id,
            "updated": filtered,
            "config": dict(_CONFIG["models"][model_id]),
        }

        if was_running and requires_restart:
            self._schedule_restart(
                model_id, MODELS[model_id],
                "patch", response_data,
                old_port=old_port, old_dedicated=old_dedicated)

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass
        self.send_json_response(response_data)

    # ─── PUT /api/models/{modelId} ───────────────────────────────────────

    def handle_api_model_put(self, model_id, data):
        from config import (
            MODELS, _CONFIG, save_config, _models_lock, invalidate_models_cache,
            get_global_mode,
        )
        from process import (
            get_running_servers, kill_process, _model_processes, _proc_lock,
            _active_processes, _active_processes_lock, _log_handles, _log_lock,
        )

        if model_id not in MODELS:
            self.send_error_response(
                400, f"Invalid or missing model id: {model_id}")
            return

        allowed = {
            "name", "desc", "filename", "port", "ctxSize", "nParallel",
            "nGpuLayers", "batchSize", "threads", "temperature",
            "maxTokens", "topP", "devices", "extraArgs", "mmproj",
            "binaryPath", "gpu", "dedicated",
            "kvQuant", "flashAttention", "draftModel", "draftGpuLayers",
        }
        updates = {
            k: v for k, v in data.items()
            if k in allowed and k != "id"
        }

        if not updates:
            self.send_error_response(400, "No valid fields to update")
            return

        # Validate port uniqueness and coerce to int
        if "port" in updates:
            try:
                new_port = int(updates["port"])
            except (ValueError, TypeError):
                self.send_error_response(400, "Port must be an integer")
                return
            if not (1 <= new_port <= 65535):
                self.send_error_response(400, "Port must be between 1 and 65535")
                return
            for existing_id, existing_cfg in MODELS.items():
                if (existing_id != model_id
                        and existing_cfg.get("port") == new_port):
                    self.send_error_response(
                        409,
                        f"Port {new_port} is already assigned to model "
                        f"'{existing_id}'")
                    return
            updates["port"] = new_port
            updates["endpoint"] = f"http://localhost:{new_port}/v1"

        clear_binary_path = "binaryPath" in updates and not str(updates["binaryPath"] or "").strip()
        if clear_binary_path:
            updates.pop("binaryPath", None)

        runtime_params = {
            "ctxSize", "nParallel", "nGpuLayers", "batchSize", "threads",
            "extraArgs", "devices", "mmproj", "port", "filename", "binaryPath",
            "kvQuant", "flashAttention", "draftModel", "draftGpuLayers",
            "dedicated",
        }
        requires_restart = bool(runtime_params & set(updates.keys())) or clear_binary_path

        old_cfg = dict(MODELS[model_id])
        old_port = old_cfg.get("port")
        old_dedicated = bool(old_cfg.get("dedicated", False))

        was_running = self._model_was_running(
            model_id, old_cfg,
            "PUT", requires_restart)

        with _models_lock:
            if clear_binary_path:
                _CONFIG["models"][model_id].pop("binaryPath", None)
            _CONFIG["models"][model_id].update(updates)
            invalidate_models_cache()
            cfg_snapshot = dict(_CONFIG)
        save_config(cfg_snapshot)

        response_data = {
            "success": True,
            "model": model_id,
            "updated": updates,
            "config": dict(_CONFIG["models"][model_id]),
        }

        if was_running and requires_restart:
            self._schedule_restart(
                model_id, MODELS[model_id],
                "put", response_data,
                old_port=old_port, old_dedicated=old_dedicated)

        try:
            import telemetry
            telemetry.schedule_immediate_telemetry()
        except Exception:
            pass
        self.send_json_response(response_data)

    # ─── File listing ────────────────────────────────────────────────────

    def handle_api_files(self):
        from config import _CONFIG
        data_dir = _CONFIG.get("dataDir", "~/models")
        expanded = os.path.expanduser(data_dir)

        if not os.path.isdir(expanded):
            self.send_json_response({
                "files": [], "dataDir": data_dir,
                "dataDirExists": False,
            })
            return

        files = []
        for root, dirs, filenames in os.walk(expanded):
            depth = root[len(expanded):].count(os.sep)
            if depth > 2:
                dirs.clear()
                continue
            for fn in sorted(filenames):
                lower = fn.lower()
                if (lower.endswith(".gguf")
                        or lower.endswith(".bin")
                        or lower.endswith(".safetensors")):
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, expanded)
                    try:
                        size = os.path.getsize(full)
                    except OSError:
                        size = 0
                    files.append({
                        "name": fn,
                        "path": rel.replace(os.sep, "/"),
                        "fullPath": full,
                        "size": size,
                        "sizeHuman": _human_size(size),
                    })

        self.send_json_response({
            "files": files, "dataDir": data_dir,
            "dataDirExists": True,
        })

    # ─── Hugging Face hub + VRAM estimator ───────────────────────────────

    def handle_api_hub_search(self, query):
        """GET /api/hub/search?q=...&limit=N - search the HF hub for GGUF repos."""
        import downloader
        q = (query.get("q", [""])[0] or "").strip()
        if not q:
            self.send_error_response(400, "Missing 'q' search query")
            return
        try:
            limit = int(query.get("limit", ["20"])[0])
        except (ValueError, TypeError):
            limit = 20
        limit = max(1, min(limit, 100))
        try:
            results = downloader.search_hub(q, limit)
        except Exception as e:
            print(f"[hub] search failed: {e}")
            self.send_error_response(502, f"Hub search failed: {e}")
            return
        self.send_json_response({"results": results, "count": len(results)})

    def handle_api_hub_files(self, query):
        """GET /api/hub/files?repo=owner/name - list gguf/mmproj files in a repo."""
        import downloader
        repo = (query.get("repo", [""])[0] or "").strip()
        if not repo:
            self.send_error_response(400, "Missing 'repo' parameter")
            return
        try:
            files = downloader.list_repo_files(repo)
        except Exception as e:
            print(f"[hub] file listing failed for {repo}: {e}")
            self.send_error_response(502, f"File listing failed: {e}")
            return
        self.send_json_response({"repo": repo, "files": files, "count": len(files)})

    def handle_api_hub_downloads(self):
        """GET /api/hub/downloads - report in-flight/recent download tasks."""
        import downloader
        try:
            tasks = downloader.get_tasks_status(include_finished=True)
        except Exception as e:
            print(f"[hub] download status failed: {e}")
            self.send_error_response(502, f"Download status failed: {e}")
            return
        self.send_json_response({"downloads": tasks, "count": len(tasks)})

    def handle_api_vram_estimate(self, query):
        """GET /api/vram/estimate?model=<id>&ctx=N&ngl=N - VRAM footprint breakdown.

        ctx/ngl are optional overrides; they default to the model's stored
        values. Returns a MiB breakdown (weights / KV cache / overhead) plus
        a recommended layer count for the currently free VRAM.
        """
        import vram
        from config import MODELS, _CONFIG
        from process import get_gpu_telemetry

        model_id = (query.get("model", [""])[0] or "").strip()
        if not model_id or model_id not in MODELS:
            self.send_error_response(400, "Missing or unknown 'model' id")
            return

        cfg = dict(MODELS[model_id])
        cfg.setdefault("dataDir", _CONFIG.get("dataDir", "~/models"))

        ctx_size = None
        n_gpu_layers = None
        try:
            if query.get("ctx"):
                ctx_size = int(query["ctx"][0])
                if ctx_size < 0:
                    self.send_error_response(400, "ctx must be non-negative")
                    return
            if query.get("ngl"):
                n_gpu_layers = int(query["ngl"][0])
        except (ValueError, TypeError):
            self.send_error_response(400, "ctx and ngl must be integers")
            return

        try:
            estimate = vram.estimate_vram_usage(
                cfg, ctx_size, n_gpu_layers)
        except Exception as e:
            print(f"[vram] estimate failed for {model_id}: {e}")
            self.send_error_response(502, f"VRAM estimate failed: {e}")
            return

        # Attach an auto-tune suggestion using vendor-matched free VRAM.
        from process import get_free_vram_mib
        free_mb = float(get_free_vram_mib(cfg) or 0.0)

        recommendation = None
        if free_mb > 0:
            try:
                rec_cfg = dict(cfg)
                if ctx_size is not None:
                    rec_cfg["ctxSize"] = ctx_size
                if n_gpu_layers is not None:
                    rec_cfg["nGpuLayers"] = n_gpu_layers
                recommendation = vram.calculate_optimal_configuration(
                    rec_cfg, free_mb, free_mb)
            except Exception as e:
                print(f"[vram] optimize failed for {model_id}: {e}")

        self.send_json_response({
            "model": model_id,
            "free_vram_mib": round(free_mb, 1),
            "estimate": estimate,
            "recommendation": recommendation,
        })

    # ─── Benchmarks ──────────────────────────────────────────────────────

    def handle_api_benchmarks(self, query):
        """GET /api/benchmarks[?model=<id>] - list saved benchmark results and presets."""
        import benchmark
        model_id = (query.get("model", [""])[0] or "").strip()
        presets = benchmark.get_presets_info()
        if model_id:
            history = benchmark.get_model_benchmarks(model_id)
            self.send_json_response({
                "model": model_id,
                "latest": history[0] if history else None,
                "history": history,
                "presets": presets,
            })
        else:
            self.send_json_response({
                "benchmarks": benchmark.get_all_benchmarks(),
                "presets": presets,
            })

    def handle_api_benchmark(self, data):
        """POST /api/benchmark - run a standardized speed & VRAM smoke test."""
        import benchmark
        from config import MODELS

        model_id = (data.get("model") or "").strip() if isinstance(data.get("model"), str) else ""
        if not model_id or model_id not in MODELS:
            self.send_error_response(400, "Invalid or missing 'model' parameter")
            return

        preset = str(data.get("preset") or "quick").strip()
        if preset not in benchmark.BENCHMARK_PRESETS:
            self.send_error_response(
                400,
                f"Invalid preset '{preset}'. Must be one of: {', '.join(benchmark.BENCHMARK_PRESETS)}",
            )
            return

        max_tokens = None
        if data.get("max_tokens") is not None:
            try:
                max_tokens = int(data["max_tokens"])
            except (ValueError, TypeError):
                self.send_error_response(400, "'max_tokens' must be an integer")
                return

        try:
            result = benchmark.run_benchmark(model_id, preset=preset, max_tokens=max_tokens)
            self.send_json_response({"success": True, "result": result})
        except benchmark.BenchmarkConflictError as e:
            self.send_error_response(409, str(e))
        except proxy.ProxyError as e:
            self.send_error_response(e.status, e.message)
        except Exception as e:
            print(f"[benchmark] failed for {model_id}: {e}")
            self.send_error_response(502, f"Benchmark failed: {e}")

    # ─── Restart ─────────────────────────────────────────────────────────

    def handle_api_restart(self):
        from process import (
            stop_mcp_server, _stop_all_model_processes,
            _close_all_log_handles,
        )

        # Only treat as systemd-managed when actually launched by systemd
        running_under_systemd = bool(
            os.environ.get("INVOCATION_ID") or os.environ.get("NOTIFY_SOCKET")
        )
        if HAS_SYSTEMD and running_under_systemd:
            restart_method = "systemd"
        elif IS_DOCKER:
            restart_method = "docker"
        else:
            restart_method = "self"

        server_ref = self.server
        self.send_json_response({
            "success": True,
            "method": restart_method,
            "message": (f"Restart initiated via {restart_method}. "
                        f"Connection will temporarily drop."),
        })

        def do_restart():
            time.sleep(0.5)
            print(f"[restart] Restart via {restart_method}. Cleaning up...")
            stop_mcp_server()
            _stop_all_model_processes()
            _close_all_log_handles()

            if restart_method == "self":
                try:
                    server_ref.server_close()
                except Exception:
                    pass
                print("[restart] Self-restarting...")
                script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
                restart_cmd = [sys.executable, script]
                try:
                    if IS_WINDOWS:
                        subprocess.Popen(
                            restart_cmd,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                    else:
                        subprocess.Popen(
                            restart_cmd, start_new_session=True)
                    print("[restart] New server process spawned.")
                except Exception as e:
                    print(f"[restart] Failed to spawn new server: {e}")

            print("[restart] Exiting current process...")
            os._exit(0)

        threading.Thread(target=do_restart, daemon=True).start()

    # ─── Private helpers (shared between patch/put) ──────────────────────

    def _model_was_running(self, model_id, model_cfg, method, requires_restart):
        """Return True if *model_id* was running and needs a restart."""
        from config import get_global_mode
        from process import (
            get_running_servers, _cleanup_stale_tracked_processes,
            is_llama_server, _model_processes, _proc_lock,
        )

        if not requires_restart:
            return False

        running = get_running_servers()
        mode = get_global_mode()
        old_port = model_cfg.get("port")

        if mode == "multi_port" and old_port and old_port in running:
            return True
        elif mode == "single_port":
            _cleanup_stale_tracked_processes()
            with _proc_lock:
                for mid, proc in list(_model_processes.items()):
                    if mid == model_id and is_llama_server(proc.pid):
                        return True
        return False

    def _schedule_restart(self, model_id, new_model_cfg, method_tag, response_data,
                          old_port=None, old_dedicated=False):
        """Schedule a model restart in a background thread after config save."""
        from config import _CONFIG, get_global_mode
        from process import (
            get_running_servers, kill_process, _cleanup_stale_tracked_processes,
            _model_processes, _proc_lock,
            _active_processes, _active_processes_lock,
            _log_handles, _log_lock, touch_model_activity,
        )

        def do_restart():
            time.sleep(0.5)
            log_file = None
            try:
                running = get_running_servers()
                mode = get_global_mode()
                master_port = int(_CONFIG.get("masterPort", 9000))
                new_port = new_model_cfg.get("port")
                new_dedicated = bool(new_model_cfg.get("dedicated", False))

                stop_port = (
                    old_port if (mode == "multi_port" or old_dedicated)
                    else master_port
                )
                target_port = (
                    new_port if (mode == "multi_port" or new_dedicated)
                    else master_port
                )

                # Stop existing process on its previous port
                if stop_port and stop_port in running:
                    pid = running[stop_port]["pid"]
                    kill_process(pid)
                    with _proc_lock:
                        for mid2, proc in list(_model_processes.items()):
                            try:
                                if proc.pid == pid or mid2 == model_id:
                                    _model_processes.pop(mid2, None)
                                    with _active_processes_lock:
                                        _active_processes.discard(mid2)
                            except Exception:
                                pass
                    with _log_lock:
                        handle = _log_handles.pop(model_id, None)
                        if handle:
                            try:
                                handle.close()
                            except OSError:
                                pass
                else:
                    _cleanup_stale_tracked_processes()

                if stop_port:
                    self._wait_for_port_free(stop_port)
                if target_port and target_port != stop_port:
                    self._wait_for_port_free(target_port)

                binary_path = (
                    new_model_cfg.get("binaryPath")
                    or _CONFIG.get("binaryPath")
                    or self._default_binary_path()
                )
                data_dir = _CONFIG.get("dataDir", "~/models")
                cmd_args, _ = self._build_cmd(
                    new_model_cfg, binary_path, data_dir, target_port)

                log_dir = os.path.dirname(new_model_cfg["logPath"])
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                log_file = open(new_model_cfg["logPath"], "w", buffering=1)
                with _log_lock:
                    old_handle = _log_handles.get(model_id)
                    _log_handles[model_id] = log_file
                if old_handle:
                    try:
                        old_handle.close()
                    except OSError:
                        pass

                from process import get_process_env
                proc_kwargs = {
                    "stdout": log_file,
                    "stderr": subprocess.STDOUT,
                    "env": get_process_env(binary_path),
                }
                if not IS_WINDOWS:
                    proc_kwargs["start_new_session"] = True

                proc = subprocess.Popen(cmd_args, **proc_kwargs)
                with _proc_lock:
                    _model_processes[model_id] = proc
                    with _active_processes_lock:
                        _active_processes.add(model_id)
                touch_model_activity(model_id, target_port, proc.pid)

                print(f"[{method_tag}_restart] "
                      f"Model {model_id} restarted with new config on port {target_port}")
            except Exception as e:
                print(f"[{method_tag}_restart] "
                      f"Failed to restart model {model_id}: {e}")
                with _log_lock:
                    if _log_handles.get(model_id) is log_file:
                        _log_handles.pop(model_id, None)
                if log_file is not None:
                    try:
                        log_file.close()
                    except OSError:
                        pass
                with _proc_lock:
                    _model_processes.pop(model_id, None)
                    with _active_processes_lock:
                        _active_processes.discard(model_id)

        threading.Thread(target=do_restart, daemon=True).start()
        response_data["restarted"] = True
        response_data["message"] = (
            "Configuration saved. Model is restarting with new settings.")


# ─── Top-level imports that need module-level state ────────────────────────
from http.server import BaseHTTPRequestHandler
import signal


def _human_size(size_bytes):
    """Convert bytes to human-readable size (e.g., 1.5 GB)."""
    if size_bytes == 0:
        return "0 B"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"
