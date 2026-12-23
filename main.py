#!/usr/bin/env python3
"""
Main entry point for llama-shift server.
This file imports from modular components and sets up the HTTP/WebSocket servers.
"""

import asyncio
import hmac
import os
import signal
import threading
import urllib.parse

import websockets

# Import from modular components
from config import (
    _CONFIG, STATIC_DIR,
    HAS_SYSTEMD, IS_WINDOWS, IS_DOCKER, RUNTIME_ENV,
    get_server_port, get_bind_host, get_ws_port,
)
from process import (
    _stop_all_model_processes, _close_all_log_handles,
    start_mcp_server, stop_mcp_server, start_idle_reaper, stop_idle_reaper,
)
from telemetry import (
    add_ws_client, remove_ws_client, set_ws_loop,
    build_telemetry_payload, _telemetry_broadcast_loop,
)
from api import SwitcherAPIHandler, ThreadedServer, set_server_ready
from version import __version__


def _ws_request_authorized(ws):
    """Enforce managementApiKey and same-host Origin checks on WebSocket upgrades."""
    headers = {}
    req = getattr(ws, "request", None)
    if req is not None and getattr(req, "headers", None) is not None:
        headers = {k.lower(): v for k, v in req.headers.items()}
    elif getattr(ws, "request_headers", None) is not None:
        headers = {k.lower(): v for k, v in ws.request_headers.items()}

    origin = headers.get("origin", "")
    host = headers.get("host", "")
    if origin:
        try:
            parsed_origin = urllib.parse.urlparse(origin)
            origin_host = parsed_origin.netloc
        except Exception:
            origin_host = ""
        from config import get_allowed_origins
        allowed_origins = get_allowed_origins()
        origin_clean = origin.strip().rstrip("/")
        host_name = host.split(":", 1)[0] if host else ""
        origin_host_name = origin_host.split(":", 1)[0] if origin_host else ""
        if origin_clean not in allowed_origins and (not host_name or origin_host_name != host_name):
            return False

    key = _CONFIG.get("managementApiKey") if isinstance(_CONFIG, dict) else None
    if not key:
        return True

    presented = headers.get("x-api-key", "")
    if not presented:
        auth = headers.get("authorization", "")
        if auth.startswith("Bearer "):
            presented = auth[len("Bearer "):].strip()
    if not presented:
        path = getattr(req, "path", None) if req is not None else getattr(ws, "path", "")
        if path:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(path).query)
            presented = (qs.get("token") or qs.get("api_key") or [""])[0]

    return bool(presented) and hmac.compare_digest(
        presented.encode("utf-8"), str(key).encode("utf-8")
    )


def _check_insecure_bind_warning(bind_host, server_port, cfg=None):
    """Return a prominent [WARN] message when exposed beyond localhost without managementApiKey."""
    host_norm = str(bind_host or "").strip().lower()
    if host_norm in ("127.0.0.1", "localhost", "::1"):
        return None
    config_obj = _CONFIG if cfg is None else cfg
    if str((config_obj or {}).get("managementApiKey") or "").strip():
        return None
    return (
        f"[WARN] LlamaShift is listening on {bind_host}:{server_port} with NO managementApiKey configured! "
        f"Anyone on the network can control models and edit config. "
        f"Set 'managementApiKey' in config.json or restrict bindHost to '127.0.0.1' (LLAMASHIFT_HOST=127.0.0.1)."
    )


def main():
    """Main entry point for the server."""
    os.makedirs(STATIC_DIR, exist_ok=True)

    shutdown_requested = threading.Event()

    def _request_shutdown(signum=None, frame=None):
        shutdown_requested.set()

    # Keep signal handlers lock-free so they can never self-deadlock.
    if not IS_WINDOWS:
        signal.signal(signal.SIGINT, _request_shutdown)
        signal.signal(signal.SIGTERM, _request_shutdown)
    else:
        signal.signal(signal.SIGINT, _request_shutdown)

    handler = SwitcherAPIHandler
    bind_host = get_bind_host()
    server_port = get_server_port()
    ws_port = get_ws_port()

    with ThreadedServer((bind_host, server_port), handler) as httpd:
        print(f"{'='*50}")
        print(f"  LlamaShift Backend v{__version__}")
        print(f"  Runtime: {RUNTIME_ENV}")
        print(f"  URL: http://localhost:{server_port} (bind {bind_host})")
        print(f"  Static: {STATIC_DIR}")
        print(f"  Restart: {'systemd' if HAS_SYSTEMD else 'docker' if IS_DOCKER else 'self'}")
        print(f"{'='*50}")

        warn_msg = _check_insecure_bind_warning(bind_host, server_port)
        if warn_msg:
            print(warn_msg, flush=True)

        set_server_ready()

        # Start HTTP thread BEFORE MCP server so MCP's startup connectivity check succeeds.
        http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_thread.start()

        # Start the idle reaper before MCP: start_mcp_server() blocks for
        # several seconds on the MCP subprocess import/connectivity check,
        # and the reaper has no dependency on MCP.
        if float(_CONFIG.get("idleTimeoutSeconds", 0) or 0) > 0:
            start_idle_reaper()

        start_mcp_server()

        async def _ws_handler(ws):
            if not _ws_request_authorized(ws):
                try:
                    await ws.close(code=4401, reason="Unauthorized")
                except Exception:
                    pass
                return
            add_ws_client(ws)
            try:
                # Push an initial snapshot immediately on connect so UI renders without delay
                try:
                    import json as _json
                    initial = await asyncio.to_thread(build_telemetry_payload)
                    await asyncio.wait_for(ws.send(_json.dumps(initial)), timeout=2.0)
                except Exception:
                    pass
                async for _ in ws:
                    pass
            finally:
                remove_ws_client(ws)

        async def _watch_shutdown(stop_event: asyncio.Event):
            while not shutdown_requested.is_set():
                await asyncio.sleep(0.1)
            stop_event.set()

        async def run_ws():
            loop = asyncio.get_running_loop()
            set_ws_loop(loop)
            stop_event = asyncio.Event()
            watcher = asyncio.create_task(_watch_shutdown(stop_event))
            try:
                async with websockets.serve(_ws_handler, bind_host, ws_port):
                    await _telemetry_broadcast_loop(stop_event=stop_event)
            finally:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass
                set_ws_loop(None)

        print(f"[ws] WebSocket telemetry server listening on {bind_host}:{ws_port}")

        try:
            asyncio.run(run_ws())
        except OSError as e:
            print(f"[ws] ERROR: cannot bind WebSocket telemetry port {ws_port}: {e}. "
                  f"HTTP keeps serving; set WS_PORT to use another port.")
            try:
                while not shutdown_requested.is_set() and http_thread.is_alive():
                    shutdown_requested.wait(timeout=0.5)
            except (KeyboardInterrupt, SystemExit):
                pass
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            print("\n[shutdown] Cleaning up server resources...")
            try:
                httpd.shutdown()
            except Exception:
                pass
            stop_idle_reaper()
            stop_mcp_server()
            _stop_all_model_processes()
            _close_all_log_handles()


if __name__ == "__main__":
    main()
