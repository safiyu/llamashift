#!/usr/bin/env python3
"""
Telemetry module for llama-shift server.
Handles WebSocket broadcasting of system and GPU telemetry.
"""

import asyncio
import json
import threading
import time

# Connected WebSocket clients subscribed to telemetry updates
_ws_clients = set()
_ws_lock = threading.Lock()
_ws_loop = None

# Background task interval for telemetry broadcast (seconds)
_TELEMETRY_INTERVAL = 2.0

# Tracks last seen llama-server task_id per port to detect direct activity
_port_last_task_id = {}


def set_ws_loop(loop):
    """Register the main asyncio event loop used by WebSocket clients."""
    global _ws_loop
    _ws_loop = loop


def schedule_ws_broadcast(data: dict):
    """Thread-safe broadcast onto the WebSocket event loop (never spawns a new loop)."""
    loop = _ws_loop
    if loop is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(lambda: asyncio.create_task(_ws_broadcast(data)))
    except RuntimeError:
        pass


def build_telemetry_payload() -> dict:
    """Collect host, GPU, and model status into a single telemetry message."""
    from process import get_host_stats, get_gpu_telemetry

    host_stats = get_host_stats()
    gpu_stats = get_gpu_telemetry()
    status_snapshot = _get_status_snapshot(host_stats=host_stats)
    return {
        "type": "telemetry",
        "timestamp": time.time(),
        "host": host_stats,
        "gpu": gpu_stats,
        "status": status_snapshot,
    }


def schedule_immediate_telemetry():
    """Trigger an out-of-band telemetry broadcast after state mutations."""
    loop = _ws_loop
    if loop is None or loop.is_closed() or get_ws_client_count() == 0:
        return

    async def _push():
        try:
            payload = await asyncio.to_thread(build_telemetry_payload)
            await _ws_broadcast(payload)
        except Exception as e:
            print(f"[ws] Immediate broadcast error: {e}")

    try:
        loop.call_soon_threadsafe(lambda: asyncio.create_task(_push()))
    except RuntimeError:
        pass


async def _ws_broadcast(data: dict):
    """Broadcast telemetry data concurrently to all connected WebSocket clients."""
    with _ws_lock:
        clients = list(_ws_clients)
    if not clients:
        return
    message = json.dumps(data)

    async def _send_one(client):
        try:
            await asyncio.wait_for(client.send(message), timeout=2.0)
            return None
        except Exception:
            return client

    results = await asyncio.gather(*(_send_one(c) for c in clients), return_exceptions=True)
    disconnected = {r for r in results if r is not None and not isinstance(r, BaseException)}
    if disconnected:
        with _ws_lock:
            _ws_clients.difference_update(disconnected)


async def _telemetry_broadcast_loop(stop_event: asyncio.Event | None = None):
    """Periodically broadcast system + GPU telemetry to all WebSocket clients."""
    while True:
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=_TELEMETRY_INTERVAL)
                break
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(_TELEMETRY_INTERVAL)

        if get_ws_client_count() == 0:
            continue

        try:
            telemetry = await asyncio.to_thread(build_telemetry_payload)
            await _ws_broadcast(telemetry)
        except Exception as e:
            print(f"[ws] Broadcast error: {e}")


def _get_status_snapshot(host_stats=None) -> dict:
    """Get a lightweight status snapshot (same logic as handle_api_status but returns dict)."""
    from config import get_global_mode, MODELS, _CONFIG
    from process import (
        get_running_servers, get_host_stats,
        get_process_cmdline, _process_matches_model, _cleanup_stale_tracked_processes,
        get_process_stats, _mcp_process, _mcp_lock, get_model_context_stats,
        _cmdline_matches_model_file,
    )

    mode = get_global_mode()
    _cleanup_stale_tracked_processes()
    running = get_running_servers()
    if host_stats is None:
        host_stats = get_host_stats()

    status_list = []
    for model_id, config in MODELS.items():
        port = config.get("port")
        is_running = False
        pid = None

        if mode == "single_port" and not config.get("dedicated"):
            master_port = _CONFIG.get("masterPort", 9000)
            current_pid = running.get(master_port, {}).get("pid")
            if current_pid:
                cmdline = get_process_cmdline(current_pid)
                filename = config.get("filename", "")
                if filename and _cmdline_matches_model_file(cmdline, filename):
                    is_running = True
                    pid = current_pid
        else:
            if port and port in running:
                candidate_pid = running[port]["pid"]
                cmdline = get_process_cmdline(candidate_pid)
                is_running = _process_matches_model(cmdline, config, model_id, expected_port=port)
                pid = candidate_pid if is_running else None

        stats = {"cpu": 0.0, "mem": 0.0, "uptime": "Unknown"}
        shared = mode == "single_port" and not config.get("dedicated")
        eff_port = _CONFIG.get("masterPort", 9000) if shared else port
        context_stats = {"used": 0, "total": config.get("ctxSize", 0), "pct": 0.0}
        if is_running and eff_port:
            stats = get_process_stats(pid)
            context_stats = get_model_context_stats(eff_port, config.get("ctxSize"))
            if context_stats.get("is_processing"):
                from process import touch_model_activity
                touch_model_activity(model_id, eff_port, pid)
            else:
                tid = context_stats.get("task_id", -1)
                if tid is not None and tid != -1 and tid != _port_last_task_id.get(eff_port):
                    _port_last_task_id[eff_port] = tid
                    from process import touch_model_activity
                    touch_model_activity(model_id, eff_port, pid)

        last_bench = None
        try:
            import benchmark
            last_bench = benchmark.get_latest_benchmark(model_id)
        except Exception:
            last_bench = None

        status_list.append({
            **config,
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
    with _mcp_lock:
        if _mcp_process and _mcp_process.poll() is None:
            mcp_running = True

    return {
        "mode": mode,
        "masterPort": _CONFIG.get("masterPort", 9000),
        "models": status_list,
        "host": host_stats,
        "mcp": {"status": "running" if mcp_running else "stopped"},
    }


def add_ws_client(client):
    """Add a WebSocket client to the broadcast list."""
    with _ws_lock:
        _ws_clients.add(client)


def remove_ws_client(client):
    """Remove a WebSocket client to the broadcast list."""
    with _ws_lock:
        _ws_clients.discard(client)


def get_ws_client_count():
    """Get the number of connected WebSocket clients."""
    with _ws_lock:
        return len(_ws_clients)
