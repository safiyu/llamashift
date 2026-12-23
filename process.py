#!/usr/bin/env python3
"""
Process management module for llama-shift server.
Handles cross-platform process detection, stats, GPU telemetry, and process lifecycle.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

from config import IS_WINDOWS, IS_LINUX, IS_MACOS

# Global process tracker — keyed by model_id -> Popen proc
_model_processes = {}
_proc_lock = threading.Lock()

# Global process tracking for cleanup
_active_processes = set()
_active_processes_lock = threading.Lock()

# Log directory — derived from config appName (set after load)
LOG_DIR = None

# MCP server process tracking
_mcp_process = None
_mcp_lock = threading.Lock()

# Log file handles for streaming logs to clients
_log_handles = {}
_log_lock = threading.Lock()

# Security log lock
_security_log_lock = threading.Lock()

# ─── In-flight gateway requests and swap draining ──────────────────────────
# Gateway requests are counted per upstream port for their whole exchange
# (streams included) so a single_port swap can wait for them before killing
# the old model. Requests sent straight to a model port are not tracked.
_flight_cv = threading.Condition()
_inflight = {}   # port -> number of in-flight gateway requests
_swapping = {}   # port -> (incoming model id, reject_all, token) while a swap is draining or loading
_swap_seq = 0


def try_begin_request(port, model_id):
    """Count a request on *port*; False when the port is being swapped to another model."""
    with _flight_cv:
        swap = _swapping.get(port)
        if swap is not None and (swap[1] or swap[0] != model_id):
            return False
        _inflight[port] = _inflight.get(port, 0) + 1
        return True


def end_request(port):
    with _flight_cv:
        n = _inflight.get(port, 0) - 1
        if n > 0:
            _inflight[port] = n
        else:
            _inflight.pop(port, None)
        _flight_cv.notify_all()


def inflight_count(port):
    with _flight_cv:
        return _inflight.get(port, 0)


def is_swapped_out(port, model_id):
    """True when *port* is mid-swap and *model_id* is not the model coming in."""
    with _flight_cv:
        swap = _swapping.get(port)
        return swap is not None and (swap[1] or swap[0] != model_id)


def begin_swap(port, incoming_model_id, restart=False):
    """Mark *port* as swapping; returns a version token for conditional end_swap()."""
    global _swap_seq
    with _flight_cv:
        _swap_seq += 1
        token = _swap_seq
        _swapping[port] = (incoming_model_id, bool(restart), token)
        return token


def end_swap(port, token=None):
    with _flight_cv:
        current = _swapping.get(port)
        if current is None:
            return
        if token is not None and current[2] != token:
            return
        _swapping.pop(port, None)
        _flight_cv.notify_all()


def drain_port(port, timeout=None):
    """Wait until no gateway request is in flight on *port*; False if the timeout expired."""
    if timeout is None:
        from config import get_drain_timeout
        timeout = get_drain_timeout()
    deadline = time.monotonic() + float(timeout)
    with _flight_cv:
        while _inflight.get(port, 0) > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"[drain] Port {port}: {_inflight.get(port, 0)} request(s) still in flight "
                      f"after {float(timeout):.0f}s, proceeding with the swap")
                return False
            _flight_cv.wait(min(remaining, 0.5))
    return True


def drain_and_kill(port, pid, incoming_model_id, restart=False):
    """Mark the swap, let in-flight requests finish (bounded), then kill the old model."""
    begin_swap(port, incoming_model_id, restart)
    if inflight_count(port):
        print(f"[drain] Waiting for {inflight_count(port)} in-flight request(s) on port {port}...")
    drain_port(port)
    return kill_process(pid)


def end_swap_when_healthy(swap_ports, health_port, timeout, proc=None, tokens=None):
    """Release swap marks once the new model answers /health, dies, or *timeout* expires."""
    def _run():
        import http.client
        deadline = time.monotonic() + float(timeout)
        try:
            while time.monotonic() < deadline:
                if proc is not None and proc.poll() is not None:
                    return
                conn = None
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", int(health_port), timeout=2)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    resp.read()
                    if resp.status == 200:
                        return
                except Exception:
                    pass
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                time.sleep(0.5)
        finally:
            for p in swap_ports:
                tok = tokens.get(p) if isinstance(tokens, dict) else None
                end_swap(p, tok)
    threading.Thread(target=_run, daemon=True, name="swap-release").start()


# ─── Per-model activity tracking (idle reaper) ─────────────────────────────
# model_id -> last activity timestamp (monotonic-ish via time.time()).
# A model is "active" when it has served a proxied inference request recently;
# the idle reaper terminates models that stay quiet past idleTimeoutSeconds.
_model_last_activity = {}
_model_activity_lock = threading.Lock()

# Idle-reaper worker thread
_idle_reaper_thread = None
_idle_reaper_stop = threading.Event()


def touch_model_activity(model_id, port=None, pid=None):
    """Record activity for *model_id* (optionally recording its port and pid).

    Called on every proxied inference request and on manual start, so the
    idle reaper only reclaims models that are genuinely unused.
    """
    now = time.time()
    with _model_activity_lock:
        _model_last_activity[model_id] = now
        if port is not None:
            _model_last_activity[f"{model_id}__port"] = port
        if pid is not None:
            _model_last_activity[f"{model_id}__pid"] = pid


def clear_model_activity(model_id):
    """Clear activity tracking for *model_id* when it is stopped or unloaded."""
    with _model_activity_lock:
        _model_last_activity.pop(model_id, None)
        _model_last_activity.pop(f"{model_id}__port", None)
        _model_last_activity.pop(f"{model_id}__pid", None)


def get_model_activity(model_id):
    """Return (last_activity_ts, port) for *model_id* or (None, None)."""
    with _model_activity_lock:
        ts = _model_last_activity.get(model_id)
        port = _model_last_activity.get(f"{model_id}__port")
    return ts, port


def wait_for_port_free(port, timeout=10):
    """Block until *port* is no longer accepting connections (up to *timeout* s)."""
    import socket
    for _ in range(max(1, int(timeout) * 2)):  # 0.5 s steps
        _sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            _sock.settimeout(1)
            if _sock.connect_ex(('127.0.0.1', int(port))) != 0:
                return
        finally:
            _sock.close()
        time.sleep(0.5)
    print(f"[port] Port {port} still in use after {timeout}s, proceeding anyway")

def is_model_processing(port):
    """Check if the model on *port* is currently processing a task according to /slots."""
    try:
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}/slots",
            headers={"User-Agent": "llamashift"}
        )
        with urllib.request.urlopen(req, timeout=0.8) as r:
            slots = json.loads(r.read())
            if isinstance(slots, list):
                for s in slots:
                    if s.get("is_processing"):
                        return True
    except Exception:
        pass
    return False


def reap_idle_models(idle_timeout_seconds):
    """Terminate gateway-tracked models idle longer than *idle_timeout_seconds*.

    Only models whose activity was recorded via touch_model_activity()
    (proxied requests or UI starts) are considered. Returns a list of the
    model ids that were reaped (for WebSocket notifications).
    """
    if not idle_timeout_seconds or idle_timeout_seconds <= 0:
        return []

    from config import get_global_mode, MODELS, _CONFIG
    _cleanup_stale_tracked_processes()
    running = get_running_servers()
    if not running:
        return []

    mode = get_global_mode()
    master_port = _CONFIG.get("masterPort", 9000)
    now = time.time()

    # Map model_id -> pid of a currently-running process matching that model.
    candidates = {}
    for port, info in running.items():
        pid = info.get("pid")
        if not pid:
            continue
        cmdline = get_process_cmdline(pid)
        for mid, cfg in MODELS.items():
            if mid in candidates:
                continue
            if mode == "single_port" and not cfg.get("dedicated"):
                filename = cfg.get("filename", "")
                if port == master_port and filename and _cmdline_matches_model_file(cmdline, filename):
                    candidates[mid] = (pid, port)
            else:
                if _process_matches_model(cmdline, cfg, mid, expected_port=port):
                    candidates[mid] = (pid, port)
            if len(candidates) == len(MODELS):
                break

    reap_dedicated = bool(_CONFIG.get("idleReapDedicated", False))
    reaped = []
    for mid, (pid, port) in list(candidates.items()):
        ts, _ = get_model_activity(mid)
        if ts is None:
            continue  # never touched via proxy/UI — leave it alone

        # Check process age — a process cannot be idle longer than its total runtime
        try:
            if IS_LINUX and os.path.exists(f"/proc/{pid}"):
                proc_age = now - os.path.getmtime(f"/proc/{pid}")
                if proc_age < idle_timeout_seconds:
                    continue
        except Exception:
            pass

        with _model_activity_lock:
            tracked_pid = _model_last_activity.get(f"{mid}__pid")
        if tracked_pid is not None and tracked_pid != pid:
            # Different process instance than what was recorded; update activity instead of killing
            touch_model_activity(mid, port, pid)
            continue

        if now - ts < idle_timeout_seconds:
            continue
        if MODELS[mid].get("dedicated") and not reap_dedicated:
            continue
        if inflight_count(port):
            continue  # a long stream is still being served
        if is_model_processing(port):
            print(f"[reaper] Model {mid} is busy processing on port {port}, skipping reap")
            touch_model_activity(mid, port, pid)
            continue

        # Atomically claim the port against incoming requests before killing
        global _swap_seq
        with _flight_cv:
            if _inflight.get(port, 0) > 0:
                continue
            _swap_seq += 1
            reap_token = _swap_seq
            _swapping[port] = (None, True, reap_token)

        try:
            print(f"[reaper] Model {mid} idle for {int(now - ts)}s "
                  f"(> {int(idle_timeout_seconds)}s), unloading")
            reaped.append(mid)
            clear_model_activity(mid)
            with _proc_lock:
                _model_processes.pop(mid, None)
                with _active_processes_lock:
                    _active_processes.discard(mid)
            with _log_lock:
                handle = _log_handles.pop(mid, None)
                if handle:
                    try:
                        handle.close()
                    except OSError:
                        pass
            try:
                kill_process(pid)
            except Exception as e:
                print(f"[reaper] Failed to stop {mid}: {e}")
        finally:
            end_swap(port, reap_token)
    return reaped


def start_idle_reaper(interval_seconds=15):
    """Start (once) the background idle-reaper daemon thread."""
    global _idle_reaper_thread
    if _idle_reaper_thread is not None and _idle_reaper_thread.is_alive():
        return
    _idle_reaper_stop.clear()
    _idle_reaper_thread = threading.Thread(
        target=_idle_reaper_loop, args=(interval_seconds,),
        daemon=True, name="idle-reaper")
    _idle_reaper_thread.start()
    print(f"[reaper] Idle auto-unload worker started (checks every {interval_seconds}s)")


def stop_idle_reaper():
    """Stop the background idle-reaper thread (idempotent)."""
    global _idle_reaper_thread
    _idle_reaper_stop.set()
    if _idle_reaper_thread:
        _idle_reaper_thread.join(timeout=3)
        _idle_reaper_thread = None


def _idle_reaper_loop(interval_seconds=15):
    """Worker loop: reap idle models, push state updates via WebSocket."""
    import config
    while not _idle_reaper_stop.is_set():
        try:
            timeout_s = float((config._CONFIG or {}).get("idleTimeoutSeconds", 0) or 0)
            if timeout_s > 0:
                reaped = reap_idle_models(timeout_s)
                if reaped:
                    print(f"[reaper] Unloaded idle model(s): {', '.join(reaped)}")
                    _notify_state_changed(reaped)
        except Exception as e:
            print(f"[reaper] Error: {e}")
        _idle_reaper_stop.wait(interval_seconds)


def _notify_state_changed(reaped_model_ids):
    """Push an immediate WebSocket state update onto the main WS event loop."""
    try:
        from telemetry import schedule_ws_broadcast
        from config import get_server_port

        schedule_ws_broadcast({
            "type": "state",
            "timestamp": time.time(),
            "reason": "idle_unload",
            "unloaded": reaped_model_ids,
            "gateway": f"http://localhost:{get_server_port()}/v1",
        })
    except Exception:
        pass


# ─── Cross-Platform Process Detection ──────────────────────────────────────
def _is_llama_server_cmd(cmd):
    """Return True if *cmd* is a llama-server process (ignoring grep/shells/tail)."""
    if not cmd:
        return False
    first = cmd.strip().split(None, 1)[0].strip("\"'")
    base = os.path.basename(first.replace("\\", "/")).lower()
    if base in ("grep", "egrep", "fgrep", "rg", "bash", "sh", "zsh", "fish", "tail", "cat", "less", "ps"):
        return False
    # Handle python-wrapped fake_llama_server or direct llama-server binary
    if "llama-server" in base:
        return True
    if base.startswith("python"):
        parts = cmd.strip().split(None, 2)
        if len(parts) >= 2 and "llama-server" in os.path.basename(parts[1].strip("\"'")).lower():
            return True
    return False


def get_running_servers():
    """Scans running llama-server processes on the system and maps them by port."""
    running = {}
    
    if IS_WINDOWS:
        try:
            ps_cmd = (
                "Get-CimInstance Win32_Process -Filter \"Name LIKE '%llama%'\" | "
                "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=10
            )
            if res.returncode == 0 and res.stdout.strip():
                raw = json.loads(res.stdout.strip())
                items = raw if isinstance(raw, list) else [raw]
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    pid_val = item.get("ProcessId")
                    cmd = item.get("CommandLine") or ""
                    if pid_val and _is_llama_server_cmd(cmd):
                        port_match = re.search(r'(?:--port|-p)(?:\s+|=)(\d+)', cmd)
                        if port_match:
                            running[int(port_match.group(1))] = {
                                "pid": int(pid_val), "cmd": cmd
                            }
        except Exception as e:
            print(f"[process] Windows process scan error: {e}")
    else:
        # Linux / macOS (including Docker): use ps with -ww so long args are not truncated
        try:
            res = subprocess.run(
                ["ps", "-eo", "pid,args", "-ww"],
                capture_output=True, text=True, check=True, timeout=10
            )
            lines = res.stdout.splitlines()
        except Exception as e:
            print(f"[process] Process scan error: {e}")
            return running

        for line in lines[1:]:  # skip header
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            pid_str, cmd = parts
            if _is_llama_server_cmd(cmd):
                port_match = re.search(r'(?:--port|-p)(?:\s+|=)(\d+)', cmd)
                if port_match:
                    try:
                        pid = int(pid_str)
                        running[int(port_match.group(1))] = {"pid": pid, "cmd": cmd}
                    except ValueError:
                        pass
    return running


# ─── Cross-Platform Process Stats ──────────────────────────────────────────
def get_process_stats(pid):
    """Retrieves CPU %, MEM %, and Uptime for a given PID."""
    try:
        if IS_WINDOWS:
            res = subprocess.run(
                ["powershell", "-Command",
                 f"Get-Process -Id {pid} -ErrorAction SilentlyContinue | "
                 "Select-Object @{N='CPU';E={[math]::Round($_.CPU,1)}}, "
                 "@{N='WS';E={[math]::Round($_.WorkingSet/1MB,1)}}, "
                 "@{N='Elapsed';E={$_.StartTime - (Get-Date)}}"],
                capture_output=True, text=True, timeout=10
            )
            if res.returncode == 0 and res.stdout.strip():
                # Simplified Windows stats
                return {"cpu": 0.0, "mem": 0.0, "uptime": "Running"}
        else:
            # BSD ps (macOS) has no --no-headers; "=" suppresses each header instead
            ps_args = (["ps", "-p", str(pid), "-o", "%cpu=,%mem=,etime="] if IS_MACOS
                       else ["ps", "-p", str(pid), "-o", "%cpu,%mem,etime", "--no-headers"])
            res = subprocess.run(ps_args, capture_output=True, text=True)
            if res.returncode == 0 and res.stdout.strip():
                parts = res.stdout.strip().split()
                if len(parts) >= 3:
                    return {
                        "cpu": float(parts[0]),
                        "mem": float(parts[1]),
                        "uptime": parts[2]
                    }
    except Exception:
        pass
    return {"cpu": 0.0, "mem": 0.0, "uptime": "Unknown"}


def get_model_context_stats(port, default_ctx=None):
    """Retrieve current context usage from llama-server /slots endpoint."""
    try:
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}/slots",
            headers={"User-Agent": "llamashift"}
        )
        with urllib.request.urlopen(req, timeout=0.5) as r:
            slots = json.loads(r.read())
            if isinstance(slots, list) and slots:
                total_used = 0
                max_ctx = 0
                is_processing = False
                task_id = -1
                for s in slots:
                    if s.get("is_processing"):
                        is_processing = True
                    tid = s.get("id_task", -1)
                    if tid is not None and isinstance(tid, int) and tid > task_id:
                        task_id = tid
                    n_ctx = int(s.get("n_ctx") or 0)
                    if n_ctx > max_ctx:
                        max_ctx = n_ctx
                    prompt_tokens = int(s.get("n_prompt_tokens") or 0)
                    decoded_tokens = 0
                    next_token = s.get("next_token", [])
                    if next_token and isinstance(next_token, list) and len(next_token) > 0:
                        decoded_tokens = int((next_token[0] or {}).get("n_decoded") or 0)
                    total_used += (prompt_tokens + decoded_tokens)
                if not max_ctx and default_ctx:
                    max_ctx = int(default_ctx)
                total_capacity = max_ctx * max(1, len(slots)) if len(slots) > 1 and total_used > max_ctx else max_ctx
                pct = round(min(100.0, (total_used / total_capacity * 100)), 1) if total_capacity > 0 else 0.0
                return {
                    "used": total_used,
                    "total": total_capacity,
                    "pct": pct,
                    "is_processing": is_processing,
                    "task_id": task_id,
                }
    except Exception:
        pass
    tot = int(default_ctx) if default_ctx else 0
    return {"used": 0, "total": tot, "pct": 0.0, "is_processing": False, "task_id": -1}


def get_host_stats():
    """Reads system stats - cross-platform compatible."""
    cpu_load = 0.0
    mem_used = 0
    mem_total = 0
    mem_pct = 0.0
    mem_cached = 0
    swap_used = 0
    cpu_count = 0
    cpu_model = ""
    load_avg_1m = 0.0
    load_avg_5m = 0.0
    load_avg_15m = 0.0
    cpu_temp = 0.0

    if IS_LINUX:
        # CPU load and load averages from /proc/loadavg
        try:
            with open("/proc/loadavg", "r") as f:
                loadavg_data = f.read().split()
                if len(loadavg_data) >= 4:
                    load_avg_1m = float(loadavg_data[0])
                    load_avg_5m = float(loadavg_data[1])
                    load_avg_15m = float(loadavg_data[2])
                    cpu_load = load_avg_1m
        except Exception:
            pass

        # CPU count and model name from /proc/cpuinfo
        try:
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo_data = f.read()
                cpu_count = cpuinfo_data.count("processor\t")
                for line in cpuinfo_data.splitlines():
                    if line.lower().startswith("model name") and ":" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
                if cpu_count == 0:
                    nproc_res = subprocess.run(["nproc"], capture_output=True, text=True, timeout=5)
                    if nproc_res.returncode == 0:
                        cpu_count = int(nproc_res.stdout.strip())
        except Exception:
            try:
                nproc_res = subprocess.run(["nproc"], capture_output=True, text=True, timeout=5)
                if nproc_res.returncode == 0:
                    cpu_count = int(nproc_res.stdout.strip())
            except Exception:
                cpu_count = 0

        # CPU temperature from hwmon sensors (CPU sensors only, ignore GPU/NVMe/VRM)
        _cpu_hwmon_names = (
            "coretemp", "k10temp", "zenpower", "cpu_thermal",
            "acpitz", "thinkpad", "dell_smm", "soc_thermal",
        )
        try:
            hwmon_base = "/sys/class/hwmon"
            if os.path.isdir(hwmon_base):
                for hwmon_dir in os.listdir(hwmon_base):
                    hwmon_path = os.path.join(hwmon_base, hwmon_dir)
                    hwmon_name = ""
                    temp_input_files = []
                    try:
                        if os.path.isdir(hwmon_path):
                            name_path = os.path.join(hwmon_path, "name")
                            if os.path.exists(name_path):
                                with open(name_path, "r") as nf:
                                    hwmon_name = nf.read().strip().lower()
                            if not any(n in hwmon_name for n in _cpu_hwmon_names):
                                continue
                            for f_name in os.listdir(hwmon_path):
                                if f_name.startswith("temp") and f_name.endswith("_input"):
                                    temp_input_files.append(f_name)
                    except (IOError, OSError):
                        continue

                    for temp_file in sorted(temp_input_files):
                        temp_path = os.path.join(hwmon_path, temp_file)
                        try:
                            with open(temp_path, "r") as tf:
                                temp_milli_c = int(tf.read().strip())
                                temp_c = temp_milli_c / 1000.0
                                if 20.0 <= temp_c <= 105.0:
                                    cpu_temp = max(cpu_temp, temp_c)
                        except (IOError, OSError, ValueError):
                            continue
        except Exception:
            pass

        try:
            with open("/proc/meminfo", "r") as f:
                mem_info = {}
                mem_swap_total_kb = 0
                mem_swap_used_kb = 0
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val = int(parts[1].split()[0])
                        mem_info[key] = val
                        if key == "SwapTotal":
                            mem_swap_total_kb = val
                        if key == "SwapFree":
                            mem_swap_used_kb = max(0, mem_swap_total_kb - val)
                mem_total = mem_info.get("MemTotal", 0) // 1024
                mem_free = mem_info.get("MemFree", 0) // 1024
                mem_avail = mem_info.get("MemAvailable", mem_free) // 1024
                mem_used = max(0, mem_total - mem_avail)
                mem_cached = (
                    mem_info.get("Buffers", 0)
                    + mem_info.get("Cached", 0)
                    + mem_info.get("SReclaimable", 0)
                ) // 1024
                swap_used = mem_swap_used_kb // 1024
                mem_pct = (mem_used / mem_total) * 100 if mem_total > 0 else 0.0
        except Exception:
            pass
    elif IS_WINDOWS:
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulong = ctypes.c_ulong
            
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", c_ulong),
                    ("dwMemoryLoad", c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            mem_total = stat.ullTotalPhys // (1024 * 1024)
            mem_avail = stat.ullAvailPhys // (1024 * 1024)
            mem_used = mem_total - mem_avail
            mem_pct = stat.dwMemoryLoad
            
            cpu_res = subprocess.run(
                ["powershell", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"],
                capture_output=True, text=True, timeout=10
            )
            if cpu_res.returncode == 0:
                cpu_load = float(cpu_res.stdout.strip()) / 100.0
        except Exception:
            pass
    elif IS_MACOS:
        cpu_count = os.cpu_count() or 0
        try:
            load_avg_1m, load_avg_5m, load_avg_15m = os.getloadavg()
            cpu_load = load_avg_1m
        except Exception:
            pass
        try:
            brand_res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=3
            )
            if brand_res.returncode == 0 and brand_res.stdout.strip():
                cpu_model = brand_res.stdout.strip()
            else:
                cpu_model = "Apple Silicon"
        except Exception:
            cpu_model = "Apple Silicon"
        try:
            mem_res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=3
            )
            if mem_res.returncode == 0 and mem_res.stdout.strip():
                mem_total = int(mem_res.stdout.strip()) // (1024 * 1024)
        except Exception:
            pass
        try:
            vm_res = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=3
            )
            if vm_res.returncode == 0 and vm_res.stdout:
                page_size = 4096
                m_ps = re.search(r"page size of\s+(\d+)\s+bytes", vm_res.stdout)
                if m_ps:
                    page_size = int(m_ps.group(1))
                pages = {}
                for line in vm_res.stdout.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        v_clean = v.strip().rstrip(".")
                        if v_clean.isdigit():
                            pages[k.strip()] = int(v_clean)
                used_pages = (
                    pages.get("Pages active", 0)
                    + pages.get("Pages wired down", 0)
                    + pages.get("Pages occupied by compressor", 0)
                )
                cached_pages = (
                    pages.get("Pages inactive", 0)
                    + pages.get("Pages speculative", 0)
                )
                mem_used = (used_pages * page_size) // (1024 * 1024)
                mem_cached = (cached_pages * page_size) // (1024 * 1024)
                if mem_total > 0:
                    mem_pct = min(100.0, (mem_used / mem_total) * 100)
        except Exception:
            pass
        try:
            swap_res = subprocess.run(
                ["sysctl", "-n", "vm.swapusage"],
                capture_output=True, text=True, timeout=3
            )
            if swap_res.returncode == 0 and swap_res.stdout:
                m_swap = re.search(r"used\s*=\s*([\d\.]+)\s*([KMG])", swap_res.stdout)
                if m_swap:
                    val = float(m_swap.group(1))
                    unit = m_swap.group(2)
                    if unit == "G":
                        swap_used = int(val * 1024)
                    elif unit == "K":
                        swap_used = int(val / 1024)
                    else:
                        swap_used = int(val)
        except Exception:
            pass
    else:
        # Docker fallback
        try:
            with open("/proc/loadavg", "r") as f:
                cpu_load = float(f.read().split()[0])
        except Exception:
            cpu_load = 0.0
        try:
            with open("/proc/meminfo", "r") as f:
                mem_info = {}
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        mem_info[parts[0].strip()] = int(parts[1].split()[0])
                mem_total = mem_info.get("MemTotal", 0) // 1024
                mem_avail = mem_info.get("MemAvailable", mem_info.get("MemFree", 0)) // 1024
                mem_used = mem_total - mem_avail
                mem_pct = (mem_used / mem_total) * 100 if mem_total > 0 else 0.0
        except Exception:
            pass

    cpu_count_str = f"{cpu_count} Cores" if cpu_count > 0 else "--"
    load_avg_str = ""
    if load_avg_1m > 0:
        load_avg_str = f"{load_avg_1m:.2f}"
        if cpu_count > 0:
            load_avg_str += f" / {cpu_count}"

    return {
        "cpu_load": round(cpu_load, 2),
        "cpu_count": cpu_count,
        "cpu_count_str": cpu_count_str,
        "cpu_model": cpu_model,
        "load_avg_1m": round(load_avg_1m, 2),
        "load_avg_5m": round(load_avg_5m, 2),
        "load_avg_15m": round(load_avg_15m, 2),
        "cpu_temp": round(cpu_temp, 1),
        "mem_used": mem_used,
        "mem_total": mem_total,
        "mem_cached": mem_cached,
        "swap_used": swap_used,
        "mem_pct": round(mem_pct, 1),
    }


_nvml_lib = None
_nvml_initialized = False
_nvml_lock = threading.Lock()
_cached_metal_gpu = None


def _get_nvidia_power_fallback(gpu_index=0):
    """Fallback power reader for NVIDIA GPUs when power.draw reports N/A (e.g. RTX 40-series)."""
    global _nvml_lib, _nvml_initialized
    try:
        import ctypes
        import ctypes.util
        with _nvml_lock:
            if _nvml_lib is None:
                candidates = (
                    ("nvml.dll",) if IS_WINDOWS
                    else (ctypes.util.find_library("nvidia-ml"), "libnvidia-ml.so.1", "libnvidia-ml.so")
                )
                for lib_name in candidates:
                    if not lib_name:
                        continue
                    try:
                        _nvml_lib = ctypes.CDLL(lib_name)
                        break
                    except OSError:
                        continue
            if _nvml_lib and not _nvml_initialized:
                if _nvml_lib.nvmlInit() == 0:
                    _nvml_initialized = True
        if _nvml_lib and _nvml_initialized:
            dev = ctypes.c_void_p()
            if _nvml_lib.nvmlDeviceGetHandleByIndex(int(gpu_index), ctypes.byref(dev)) == 0:
                p_mw = ctypes.c_uint()
                if _nvml_lib.nvmlDeviceGetPowerUsage(dev, ctypes.byref(p_mw)) == 0 and p_mw.value > 0:
                    return round(p_mw.value / 1000.0, 1)

                class _NvmlVal(ctypes.Union):
                    _fields_ = [
                        ('dVal', ctypes.c_double),
                        ('uiVal', ctypes.c_uint),
                        ('ulVal', ctypes.c_ulong),
                        ('ullVal', ctypes.c_ulonglong),
                        ('sval', ctypes.c_char * 8),
                    ]
                class _NvmlSample(ctypes.Structure):
                    _fields_ = [
                        ('timeStamp', ctypes.c_ulonglong),
                        ('sampleValue', _NvmlVal)
                    ]
                cnt = ctypes.c_uint(5)
                samples = (_NvmlSample * 5)()
                stype = ctypes.c_uint()
                get_samples = _nvml_lib.nvmlDeviceGetSamples
                get_samples.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint,
                    ctypes.c_ulonglong,
                    ctypes.POINTER(ctypes.c_uint),
                    ctypes.POINTER(ctypes.c_uint),
                    ctypes.POINTER(_NvmlSample),
                ]
                if get_samples(dev, 0, ctypes.c_ulonglong(0), ctypes.byref(stype), ctypes.byref(cnt), samples) == 0 and cnt.value > 0:
                    latest = samples[cnt.value - 1]
                    if stype.value == 1 and latest.sampleValue.uiVal > 0:
                        return round(latest.sampleValue.uiVal / 1000.0, 1)
                    elif stype.value == 0 and latest.sampleValue.dVal > 0:
                        return round(latest.sampleValue.dVal, 1)
    except Exception:
        pass

    try:
        res = subprocess.run(['nvidia-smi', '-q', '-d', 'POWER'], capture_output=True, text=True, timeout=3)
        if res.returncode == 0 and res.stdout:
            m = re.search(r'Power Samples.*?Avg\s*:\s*([\d\.]+)\s*W', res.stdout, re.DOTALL)
            if m:
                return float(m.group(1))
    except Exception:
        pass

    return 0.0


def get_free_vram_mib(model_cfg=None):
    """Free VRAM in MiB for the GPU used by model_cfg, or summed over all GPUs if unknown/None."""
    try:
        tele = get_gpu_telemetry() or {}
        vendor_filter = None
        if isinstance(model_cfg, dict):
            gpu_str = str(model_cfg.get("gpu", "")).lower()
            devices = [str(d).lower() for d in model_cfg.get("devices", [])]
            bin_path = str(model_cfg.get("binaryPath", "")).lower()

            if "nvidia" in gpu_str or "rtx" in gpu_str or any("cuda" in d for d in devices) or "cuda" in bin_path:
                vendor_filter = "nvidia"
            elif "amd" in gpu_str or "radeon" in gpu_str or any("rocm" in d or "hip" in d for d in devices) or "rocm" in bin_path:
                vendor_filter = "amd"

        if vendor_filter and vendor_filter in tele and isinstance(tele[vendor_filter], dict):
            gpu = tele[vendor_filter]
            total = float(gpu.get("mem_total", 0) or 0)
            used = float(gpu.get("mem_used", 0) or 0)
            if total > 0:
                return max(0.0, total - used)

        free = 0.0
        for vendor in ("nvidia", "amd"):
            gpu = tele.get(vendor)
            if not isinstance(gpu, dict):
                continue
            total = float(gpu.get("mem_total", 0) or 0)
            used = float(gpu.get("mem_used", 0) or 0)
            if total > 0:
                free += max(0.0, total - used)
        return free if free > 0 else None
    except Exception:
        return None


_cached_amd_gpu_names = {}


def _parse_amdsmi_val(v, default=0.0):
    """Safely extracts a numeric float value from amd-smi / rocm-smi outputs."""
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        val = v.get("value", default)
        unit = str(v.get("unit", "")).strip().upper()
        if val in ("N/A", "NA", "None", None, ""):
            return default
        try:
            val = float(val)
        except (ValueError, TypeError):
            return default
        if unit in ("B", "BYTES"):
            return val / (1024 * 1024)
        if unit in ("KB", "KIB"):
            return val / 1024
        if unit in ("GB", "GIB"):
            return val * 1024
        if unit in ("TB", "TIB"):
            return val * 1024 * 1024
        if unit == "MW":
            return val / 1000.0
        if unit == "UW":
            return val / 1_000_000.0
        return val
    raw_s = str(v).strip()
    if raw_s.lower() in ("n/a", "na", "none", ""):
        return default
    m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z°%]*)\s*$", raw_s)
    if not m:
        return default
    try:
        val = float(m.group(1))
    except (ValueError, TypeError):
        return default
    unit = m.group(2).upper()
    if unit in ("B", "BYTES"):
        return val / (1024 * 1024)
    if unit in ("KB", "KIB"):
        return val / 1024
    if unit in ("GB", "GIB"):
        return val * 1024
    if unit in ("TB", "TIB"):
        return val * 1024 * 1024
    if unit == "MW":
        return val / 1000.0
    if unit == "UW":
        return val / 1_000_000.0
    return val


def _first_valid_amdsmi(obj, *keys):
    """Return the first key in *obj* whose value is not None / N/A (handles dict values)."""
    if not isinstance(obj, dict):
        return None
    for k in keys:
        v = obj.get(k)
        if v is None:
            continue
        if isinstance(v, dict):
            inner = v.get("value")
            if inner is None or str(inner).strip().lower() in ("n/a", "na", "none", ""):
                continue
            return v
        if str(v).strip().lower() in ("n/a", "na", "none", ""):
            continue
        return v
    return None


def _parse_rocm_json(stdout):
    """Parse single- or multi-line JSON from rocm-smi stdout."""
    if not stdout:
        return None
    idx = stdout.find("{")
    if idx < 0:
        return None
    try:
        return json.loads(stdout[idx:])
    except json.JSONDecodeError:
        for line in stdout.splitlines():
            s = line.strip()
            if s.startswith("{"):
                try:
                    return json.loads(s)
                except json.JSONDecodeError:
                    continue
    return None


def _safe_nvidia_float(val, default=0.0):
    s = str(val or "").strip()
    if not s or s.startswith("[") or "n/a" in s.lower() or "not supported" in s.lower():
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _rocminfo_detect_devices():
    """Enumerates AMD GPUs and their VRAM via rocminfo."""
    try:
        res = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0 or not res.stdout.strip():
            return []
        agents = []
        curr = None
        curr_pool = None
        for line in res.stdout.splitlines():
            line_s = line.strip()
            if line_s.startswith("Agent ") and not line_s.startswith("Agent Type"):
                if curr and curr.get("device_type") == "GPU":
                    agents.append(curr)
                curr = {"device_type": None, "name": None, "marketing_name": None, "pools": []}
                curr_pool = None
                continue
            if curr is None:
                continue
            if line_s.startswith("Pool "):
                curr_pool = {}
                curr["pools"].append(curr_pool)
                continue
            if ":" in line_s:
                parts = line_s.split(":", 1)
                k = parts[0].strip().lower()
                v = parts[1].strip()
                if curr_pool is not None:
                    curr_pool[k] = v
                else:
                    if k == "device type":
                        curr["device_type"] = v
                    elif k == "marketing name":
                        curr["marketing_name"] = v
                    elif k == "name":
                        curr["name"] = v
        if curr and curr.get("device_type") == "GPU":
            agents.append(curr)

        devices = []
        for idx, a in enumerate(agents):
            name = a.get("marketing_name") or a.get("name") or f"AMD GPU {idx}"
            vram_mb = 0.0
            for p in a.get("pools", []):
                seg = p.get("segment", "").upper()
                if "GLOBAL" in seg:
                    size_str = p.get("size", "")
                    m = re.search(r"(\d+)", size_str)
                    if m:
                        vram_mb = max(vram_mb, float(m.group(1)) / 1024.0)
            devices.append({
                "id": f"amd-{idx}",
                "name": name,
                "type": "amd",
                "vram": vram_mb
            })
        return devices
    except Exception:
        return []


def _macos_metal_detect():
    """Detect Apple Silicon / Metal GPU info via system_profiler (cached)."""
    global _cached_metal_gpu
    if _cached_metal_gpu is not None:
        return _cached_metal_gpu
    try:
        res = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True, text=True, timeout=5
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        data = json.loads(res.stdout)
        displays = data.get("SPDisplaysDataType", []) if isinstance(data, dict) else []
        if not displays:
            return None
        chip = displays[0].get("sppci_model") or displays[0].get("_name") or "Apple Metal GPU"
        mem_total_mb = 0.0
        try:
            mem_res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=3
            )
            if mem_res.returncode == 0 and mem_res.stdout.strip():
                mem_total_mb = float(int(mem_res.stdout.strip()) / (1024 * 1024))
        except Exception:
            pass
        _cached_metal_gpu = {
            "id": "metal-0",
            "index": 0,
            "brand": "metal",
            "name": chip,
            "temp": 0.0,
            "util": 0.0,
            "mem_used": 0.0,
            "mem_total": round(mem_total_mb, 1),
            "power": 0.0,
        }
        return _cached_metal_gpu
    except Exception:
        return None


def get_gpu_telemetry():
    """Gathers real-time GPU statistics for NVIDIA, AMD, and Apple Metal.

    Returns backwards-compatible top-level 'nvidia' and 'amd' primary entries
    alongside 'metal' and the full 'gpus' list for multi-GPU rigs.
    """
    nvidia_list = []
    amd_list = []
    metal_list = []

    # 1. NVIDIA Telemetry (all detected GPUs)
    try:
        res = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits"
        ], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            for line_num, line in enumerate(res.stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    try:
                        gpu_idx = int(parts[0])
                    except ValueError:
                        gpu_idx = line_num
                    name = parts[1]
                    temp_s, util_s, mem_u_s, mem_t_s = parts[2], parts[3], parts[4], parts[5]
                    power_str = parts[6] if len(parts) >= 7 else ""
                elif len(parts) >= 5:
                    # Fallback if a mock/older output omits index column
                    gpu_idx = line_num
                    name = parts[0]
                    temp_s, util_s, mem_u_s, mem_t_s = parts[1], parts[2], parts[3], parts[4]
                    power_str = parts[5] if len(parts) >= 6 else ""
                else:
                    continue

                power_val = 0.0
                if power_str and not power_str.startswith("[") and "N/A" not in power_str:
                    try:
                        power_val = float(power_str)
                    except ValueError:
                        pass
                if power_val <= 0.0:
                    power_val = _get_nvidia_power_fallback(gpu_idx)

                nvidia_list.append({
                    "id": f"nvidia-{gpu_idx}",
                    "index": gpu_idx,
                    "brand": "nvidia",
                    "name": name,
                    "temp": _safe_nvidia_float(temp_s),
                    "util": _safe_nvidia_float(util_s),
                    "mem_used": _safe_nvidia_float(mem_u_s),
                    "mem_total": _safe_nvidia_float(mem_t_s),
                    "power": power_val,
                })
    except FileNotFoundError:
        print("[gpu] nvidia-smi not found (NVIDIA GPU may not be available)")
    except subprocess.TimeoutExpired:
        print("[gpu] nvidia-smi timed out")
    except Exception as e:
        print(f"[gpu] Error querying NVIDIA GPU: {e}")

    # 2. Apple Metal Telemetry (macOS)
    if IS_MACOS:
        metal_info = _macos_metal_detect()
        if metal_info:
            metal_list.append(dict(metal_info))

    # 3. AMD Telemetry
    if IS_WINDOWS:
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Where-Object { $_.Name -match 'AMD|RADEON|Radeon|Graphics' -and "
                "$_.Name -notmatch 'NVIDIA|Intel' } | "
                "Select-Object Name, AdapterRAM | "
                "ConvertTo-Json -Compress"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=10
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_info = json.loads(res.stdout.strip())
                items = gpu_info if isinstance(gpu_info, list) else ([gpu_info] if isinstance(gpu_info, dict) else [])
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    gpu_name = item.get("Name", "AMD Radeon GPU")
                    adapter_ram = item.get("AdapterRAM", 0)
                    amd_list.append({
                        "id": f"amd-{idx}",
                        "index": idx,
                        "brand": "amd",
                        "name": gpu_name,
                        "temp": 0.0,
                        "util": 0.0,
                        "mem_used": 0.0,
                        "mem_total": adapter_ram / (1024 * 1024) if adapter_ram else 0.0,
                        "power": 0.0,
                    })
                    print(f"[gpu] Windows AMD GPU detected: {gpu_name}")
        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            print(f"[gpu] Windows AMD GPU query failed: {e}")
    elif not IS_MACOS:
        # Linux AMD detection (supports amd-smi on ROCm 6+/10+, legacy rocm-smi, and rocminfo)
        def _amd_smi_detect():
            try:
                res = subprocess.run([
                    "amd-smi", "metric", "--json"
                ], capture_output=True, text=True, timeout=5)
                if res.returncode != 0 or not res.stdout.strip():
                    return []
                raw = json.loads(res.stdout.strip())
                gpus = raw.get("gpu_data", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                if not gpus:
                    return []

                # Populate missing GPU names once
                missing_name = any(card.get("gpu", i) not in _cached_amd_gpu_names for i, card in enumerate(gpus))
                if missing_name:
                    try:
                        name_res = subprocess.run([
                            "amd-smi", "static", "--json"
                        ], capture_output=True, text=True, timeout=5)
                        if name_res.returncode == 0 and name_res.stdout.strip():
                            s_raw = json.loads(name_res.stdout.strip())
                            s_cards = s_raw.get("gpu_data", []) if isinstance(s_raw, dict) else (s_raw if isinstance(s_raw, list) else [])
                            for sc in s_cards:
                                sc_idx = sc.get("gpu", 0)
                                sc_name = (
                                    sc.get("asic", {}).get("market_name")
                                    or sc.get("board", {}).get("product_name")
                                )
                                if sc_name:
                                    _cached_amd_gpu_names[sc_idx] = sc_name
                    except Exception:
                        pass

                roc_devs_cache = None
                results = []
                for pos, card in enumerate(gpus):
                    gpu_idx = card.get("gpu", pos)

                    temp_obj = card.get("temperature", {})
                    temp_raw = _first_valid_amdsmi(temp_obj, "edge", "hotspot", "mem")

                    usage_obj = card.get("usage", {})
                    util_raw = _first_valid_amdsmi(usage_obj, "gfx_activity", "average_gfx_activity")

                    power_obj = card.get("power", {})
                    power_raw = _first_valid_amdsmi(power_obj, "socket_power", "average_socket_power")

                    mem_obj = card.get("mem_usage", {})
                    vram_used_raw = _first_valid_amdsmi(mem_obj, "used_vram", "used_visible_vram")
                    vram_total_raw = _first_valid_amdsmi(mem_obj, "total_vram", "total_visible_vram")

                    gpu_name = _cached_amd_gpu_names.get(gpu_idx)
                    if not gpu_name:
                        if roc_devs_cache is None:
                            roc_devs_cache = _rocminfo_detect_devices()
                        if roc_devs_cache and len(roc_devs_cache) > gpu_idx:
                            gpu_name = roc_devs_cache[gpu_idx]["name"]
                            _cached_amd_gpu_names[gpu_idx] = gpu_name

                    if not gpu_name:
                        gpu_name = f"AMD Radeon GPU {gpu_idx}"

                    results.append({
                        "id": f"amd-{gpu_idx}",
                        "index": gpu_idx,
                        "brand": "amd",
                        "name": gpu_name,
                        "temp": _parse_amdsmi_val(temp_raw),
                        "util": _parse_amdsmi_val(util_raw),
                        "mem_used": _parse_amdsmi_val(vram_used_raw),
                        "mem_total": _parse_amdsmi_val(vram_total_raw),
                        "power": _parse_amdsmi_val(power_raw),
                    })
                results.sort(key=lambda g: g.get("mem_total", 0.0), reverse=True)
                return results
            except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
                return []
            except Exception as e:
                print(f"[gpu] amd-smi error: {e}")
                return []

        def _rocm_smi_detect():
            try:
                res = subprocess.run([
                    "rocm-smi",
                    "--showtemp",
                    "--showuse",
                    "--showpower",
                    "--showmeminfo", "vram",
                    "--json"
                ], capture_output=True, text=True, timeout=10)
                if res.returncode != 0 or not res.stdout.strip():
                    return []
                raw = _parse_rocm_json(res.stdout)
                if not isinstance(raw, dict) or not raw:
                    return []

                def safe_float(val, default=0.0):
                    try:
                        return float(str(val).replace("\u00b0C", "").replace("W", "").replace("%", "").strip())
                    except (ValueError, TypeError):
                        return default

                def safe_int(val, default=0):
                    try:
                        return int(str(val).strip())
                    except (ValueError, TypeError):
                        return default

                def get_field(obj, *keys):
                    for k in keys:
                        v = obj.get(k)
                        if v is not None and str(v).lower() != 'n/a':
                            return v
                    return None

                name_raw = {}
                try:
                    name_res = subprocess.run([
                        "rocm-smi", "--showproductname", "--json"
                    ], capture_output=True, text=True, timeout=5)
                    if name_res.returncode == 0 and name_res.stdout.strip():
                        parsed_names = _parse_rocm_json(name_res.stdout)
                        if isinstance(parsed_names, dict):
                            name_raw = parsed_names
                except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
                    pass

                results = []
                for pos, (card_key, card) in enumerate(sorted(raw.items())):
                    if not isinstance(card, dict):
                        continue
                    m_idx = re.search(r"(\d+)$", str(card_key))
                    gpu_idx = int(m_idx.group(1)) if m_idx else pos
                    temp_raw = get_field(card, "Temperature (Sensor edge) (C)", "Temperature (Tedge) (C)", "Temperature")
                    util_raw = get_field(card, "GPU use (%)", "GPU Utilization (%)", "Average GPU Activity (%)", "Activity (%)")
                    vram_used_raw = get_field(card, "VRAM Total Used Memory (B)", "VRAM Used (B)", "VRAM Total Used Memory")
                    vram_total_raw = get_field(card, "VRAM Total Memory (B)", "VRAM Total (B)", "VRAM Total Memory")
                    power_raw = get_field(card, "Average Graphics Package Power (W)", "Package Power (W)", "Average Package Power")
                    name_card = name_raw.get(card_key) or name_raw.get("card0", {})
                    gpu_name = name_card.get("Card Series", "AMD Radeon GPU") if isinstance(name_card, dict) else "AMD Radeon GPU"
                    results.append({
                        "id": f"amd-{gpu_idx}",
                        "index": gpu_idx,
                        "brand": "amd",
                        "name": gpu_name,
                        "temp": safe_float(temp_raw),
                        "util": safe_float(util_raw),
                        "mem_used": safe_int(vram_used_raw) / (1024 * 1024),
                        "mem_total": safe_int(vram_total_raw) / (1024 * 1024),
                        "power": safe_float(power_raw),
                    })
                results.sort(key=lambda g: g.get("mem_total", 0.0), reverse=True)
                return results
            except (FileNotFoundError, subprocess.TimeoutExpired):
                return []
            except Exception as e:
                print(f"[gpu] rocm-smi error: {e}")
                return []

        def _rocminfo_telemetry_detect():
            try:
                devs = _rocminfo_detect_devices()
                if not devs:
                    return []
                results = []
                for idx, d in enumerate(devs):
                    results.append({
                        "id": d.get("id", f"amd-{idx}"),
                        "index": idx,
                        "brand": "amd",
                        "name": d.get("name", "AMD Radeon GPU"),
                        "temp": 0.0,
                        "util": 0.0,
                        "mem_used": 0.0,
                        "mem_total": float(d.get("vram", 0.0)),
                        "power": 0.0,
                    })
                results.sort(key=lambda g: g.get("mem_total", 0.0), reverse=True)
                return results
            except Exception:
                return []

        amd_list = _amd_smi_detect()
        if not amd_list:
            amd_list = _rocm_smi_detect()
        if not amd_list:
            amd_list = _rocminfo_telemetry_detect()

    return {
        "nvidia": nvidia_list[0] if nvidia_list else None,
        "amd": amd_list[0] if amd_list else None,
        "metal": metal_list[0] if metal_list else None,
        "gpus": nvidia_list + amd_list + metal_list,
    }


def get_available_devices():
    """Enumerates available GPU devices for selection."""
    devices = []
    
    # Check for NVIDIA GPUs via nvidia-smi
    try:
        res = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits"
        ], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    devices.append({
                        "id": f"nvidia-{parts[0].strip()}",
                        "name": parts[1].strip(),
                        "type": "nvidia",
                        "vram": _safe_nvidia_float(parts[2]) if len(parts) > 2 else 0.0
                    })
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    except Exception:
        pass
    
    # Check for AMD GPUs via amd-smi (ROCm 6+ / ROCm 10)
    amd_found = False
    try:
        res = subprocess.run([
            "amd-smi", "static", "--json"
        ], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            raw = json.loads(res.stdout.strip())
            cards = raw.get("gpu_data", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for idx, card in enumerate(cards):
                gpu_id = card.get("gpu", idx)
                gpu_name = (
                    card.get("asic", {}).get("market_name")
                    or card.get("board", {}).get("product_name")
                    or f"AMD GPU {gpu_id}"
                )
                _cached_amd_gpu_names[gpu_id] = gpu_name
                vram_size = card.get("vram", {}).get("size")
                vram_mb = _parse_amdsmi_val(vram_size)
                devices.append({
                    "id": f"amd-{gpu_id}",
                    "name": gpu_name,
                    "type": "amd",
                    "vram": vram_mb
                })
                amd_found = True
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    except Exception:
        pass

    # Check for AMD GPUs via rocm-smi
    if not amd_found:
        try:
            res = subprocess.run([
                "rocm-smi",
                "--showid",
                "--showproductname",
                "--json"
            ], capture_output=True, text=True, timeout=10)
            if res.returncode == 0 and res.stdout.strip():
                raw = _parse_rocm_json(res.stdout)
                if isinstance(raw, dict) and raw:
                    vram_raw = None
                    try:
                        vram_res = subprocess.run([
                            "rocm-smi", "--showmeminfo", "vram", "--json"
                        ], capture_output=True, text=True, timeout=10)
                        if vram_res.returncode == 0 and vram_res.stdout.strip():
                            vram_raw = _parse_rocm_json(vram_res.stdout)
                    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
                        pass

                    for idx, (card_key, card) in enumerate(sorted(raw.items())):
                        if not isinstance(card, dict):
                            continue
                        gpu_name = card.get("Card Series", "AMD Radeon GPU")
                        vram_mb = 0.0
                        if isinstance(vram_raw, dict):
                            vram_card = vram_raw.get(card_key, {})
                            vram_total = vram_card.get("VRAM Total Memory (B)", 0)
                            try:
                                vram_mb = float(vram_total) / (1024 * 1024) if vram_total else 0.0
                            except (ValueError, TypeError):
                                vram_mb = 0.0
                        devices.append({
                            "id": f"amd-{idx}",
                            "name": gpu_name,
                            "type": "amd",
                            "vram": vram_mb
                        })
                        amd_found = True
        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
        except Exception:
            pass

    # Fallback to rocminfo if neither amd-smi nor rocm-smi yielded AMD devices
    if not amd_found:
        try:
            roc_devs = _rocminfo_detect_devices()
            if roc_devs:
                devices.extend(roc_devs)
                amd_found = True
        except Exception:
            pass
    
    # Fallback for Windows AMD detection (via PowerShell)
    if IS_WINDOWS and not devices:
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Where-Object { $_.Name -match 'AMD|RADEON|Radeon|Graphics' -and "
                "$_.Name -notmatch 'NVIDIA|Intel' } | "
                "Select-Object Name, AdapterRAM | "
                "ConvertTo-Json -Compress"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=10
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_info = json.loads(res.stdout.strip())
                items = gpu_info if isinstance(gpu_info, list) else ([gpu_info] if isinstance(gpu_info, dict) else [])
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    gpu_name = item.get("Name", "AMD Radeon GPU")
                    adapter_ram = item.get("AdapterRAM", 0)
                    devices.append({
                        "id": f"amd-{idx}",
                        "name": gpu_name,
                        "type": "amd",
                        "vram": adapter_ram / (1024 * 1024) if adapter_ram else 0.0
                    })
        except Exception:
            pass
    
    # Check for Apple Metal GPU (macOS)
    if IS_MACOS:
        metal_info = _macos_metal_detect()
        if metal_info:
            devices.append({
                "id": metal_info["id"],
                "name": metal_info["name"],
                "type": "metal",
                "vram": metal_info["mem_total"],
            })

    return devices


def get_process_cmdline(pid):
    """Get the command line arguments of a process as a string."""
    try:
        if IS_LINUX:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
            if not raw:
                return ""
            cmdline = raw.decode("utf-8", errors="replace").replace("\x00", " ").strip()
            return cmdline
        elif IS_WINDOWS:
            res = subprocess.run(
                ["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine", "/format:list"],
                capture_output=True, text=True, timeout=5
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "CommandLine=" in line:
                        return line.split("=", 1)[1].strip('" ')
            return ""
        elif IS_MACOS:
            res = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "args="],
                                 capture_output=True, text=True, timeout=5)
            return res.stdout.strip() if res.returncode == 0 else ""
        return ""
    except Exception:
        return ""


def get_process_env(binary_path):
    """Return an execution environment with appropriate LD_LIBRARY_PATH for the given binary.

    Prevents dynamic library collisions between ROCm and CUDA builds of llama-server.
    """
    proc_env = dict(os.environ)
    if not binary_path:
        return proc_env
    bin_dir = os.path.dirname(os.path.abspath(binary_path))
    old_ld = proc_env.get("LD_LIBRARY_PATH", "")
    # Strip any competing llama.cpp build dirs so ROCm and CUDA builds don't cross-link
    ld_parts = [p for p in old_ld.split(":") if p and not ("llama.cpp" in p and p != bin_dir)]
    proc_env["LD_LIBRARY_PATH"] = ":".join([bin_dir] + ld_parts)
    return proc_env


def _cmdline_matches_model_file(cmdline, filename):
    """Return True if *cmdline* passes *filename* via --model / -m (not --model-draft or --mmproj)."""
    if not cmdline or not filename:
        return False
    import shlex
    try:
        tokens = shlex.split(cmdline, posix=not IS_WINDOWS)
    except ValueError:
        tokens = cmdline.split()

    target_norm = filename.replace("\\", "/").lower()
    target_base = os.path.basename(target_norm)

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        arg_val = None
        if tok in ("--model", "-m") and i + 1 < len(tokens):
            arg_val = tokens[i + 1]
            i += 2
        elif tok.startswith("--model="):
            arg_val = tok.split("=", 1)[1]
            i += 1
        else:
            i += 1
            continue

        val_norm = arg_val.strip("\"'").replace("\\", "/").lower()
        if (
            val_norm == target_norm
            or os.path.basename(val_norm) == target_base
            or ("/" in target_norm and val_norm.endswith("/" + target_norm))
        ):
            return True
    return False


def _process_matches_model(cmdline, model_cfg, model_id, expected_port=None):
    """Check if a process's command line matches this model and its effective port."""
    if not cmdline or not isinstance(model_cfg, dict):
        return False

    if "llama-server" not in cmdline.lower():
        return False

    if expected_port is None:
        try:
            from config import get_global_mode, _CONFIG
            if get_global_mode() == "single_port" and not model_cfg.get("dedicated"):
                expected_port = (_CONFIG or {}).get("masterPort", 9000)
            else:
                expected_port = model_cfg.get("port")
        except Exception:
            expected_port = model_cfg.get("port")

    port_match = False
    if expected_port is not None and str(expected_port) != "":
        port_match = bool(
            re.search(rf"(?:--port|-p)(?:\s+|=){re.escape(str(expected_port))}(?:\s|$)", cmdline)
        )

    filename = model_cfg.get("filename", "")
    if not filename:
        return False

    return port_match and _cmdline_matches_model_file(cmdline, filename)


def _cleanup_stale_tracked_processes():
    """Remove tracked model processes that are dead or no longer match their config."""
    from config import MODELS
    with _proc_lock:
        snapshot = list(_model_processes.items())

    stale = []
    for mid, proc in snapshot:
        dead = False
        if proc.poll() is not None:
            dead = True
        elif not is_llama_server(proc.pid):
            dead = True
        else:
            cmdline = get_process_cmdline(proc.pid)
            cfg = MODELS.get(mid)
            if cfg is not None and not _process_matches_model(cmdline, cfg, mid):
                dead = True
        if dead:
            stale.append((mid, proc))

    stale_models = []
    if stale:
        with _proc_lock:
            for mid, proc in stale:
                if _model_processes.get(mid) is proc:
                    _model_processes.pop(mid, None)
                    stale_models.append(mid)
                    with _active_processes_lock:
                        _active_processes.discard(mid)
    return stale_models


def _human_size(bytes_val):
    """Format bytes into human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if abs(bytes_val) < 1024.0:
            return f"{bytes_val:.1f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.1f} PB"


def read_last_lines(filepath, n=100):
    """Reads the last n lines of a file safely."""
    if not os.path.exists(filepath):
        return "Server logs will populate here once the model starts..."
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
            return "".join(lines[-n:])
    except Exception as e:
        return f"Error reading log file: {str(e)}"


def is_llama_server(pid):
    """Check if a PID is actually a running llama-server process."""
    try:
        if IS_LINUX:
            with open(f"/proc/{pid}/cmdline", "r") as f:
                cmdline = f.read()
            return "llama-server" in cmdline
        elif IS_WINDOWS:
            res = subprocess.run(
                ["powershell", "-Command",
                 f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).MainModule.FileName"],
                capture_output=True, text=True, timeout=5
            )
            if res.returncode == 0:
                return "llama-server" in res.stdout.lower()
            return False
        else:
            res = subprocess.run(
                ["ps", "-ww", "-p", str(pid), "-o", "args="],
                capture_output=True, text=True
            )
            return res.returncode == 0 and "llama-server" in res.stdout
    except (FileNotFoundError, PermissionError, ProcessLookupError, subprocess.TimeoutExpired):
        return False


def get_child_processes(pid):
    """Get a list of child process PIDs for a given parent PID."""
    child_pids = []
    try:
        if IS_WINDOWS:
            try:
                cmd = f'(Get-Process -Id {pid} -ErrorAction SilentlyContinue).Children | Select-Object -ExpandProperty Id'
                res = subprocess.run(["powershell", "-Command", cmd], 
                                    capture_output=True, text=True, timeout=5)
                if res.returncode == 0 and res.stdout.strip():
                    for line in res.stdout.strip().split('\n'):
                        try:
                            child_pids.append(int(line.strip()))
                        except ValueError:
                            pass
            except Exception:
                pass
        elif IS_MACOS:
            try:
                res = subprocess.run(["pgrep", "-P", str(pid)],
                                    capture_output=True, text=True, timeout=5)
                if res.returncode == 0 and res.stdout.strip():
                    for line in res.stdout.split():
                        try:
                            child_pids.append(int(line.strip()))
                        except ValueError:
                            pass
            except Exception:
                pass
        else:
            try:
                res = subprocess.run(["ps", "--ppid", str(pid), "-o", "pid=", "--no-headers"],
                                    capture_output=True, text=True, timeout=5)
                if res.returncode == 0 and res.stdout.strip():
                    for line in res.stdout.strip().split('\n'):
                        try:
                            child_pids.append(int(line.strip()))
                        except ValueError:
                            pass
            except Exception:
                pass
    except Exception:
        pass
    return child_pids


def _is_zombie(pid):
    """True if Linux /proc/<pid>/stat reports state Z (zombie)."""
    if not IS_LINUX:
        return False
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            stat = f.read()
        rparen = stat.rfind(")")
        if rparen >= 0:
            state = stat[rparen + 2:rparen + 3]
            return state == "Z"
    except OSError:
        pass
    return False


def _pid_gone(pid):
    """True once *pid* no longer exists; reaps our own child first, since a zombie still answers kill(pid, 0)."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def kill_process(pid):
    """Gracefully terminates a process by PID, including all child processes."""
    pid = int(pid)
    if _is_zombie(pid):
        return _pid_gone(pid)
    if not is_llama_server(pid):
        print(f"[!] PID {pid} is not a llama-server, skipping")
        return True

    child_pids = get_child_processes(pid)
    if child_pids:
        print(f"[shutdown] Found {len(child_pids)} child process(es) of PID {pid}, terminating...")
        for child_pid in child_pids:
            if is_llama_server(child_pid):
                print(f"[shutdown] Terminating child process PID {child_pid}")
                try:
                    if IS_WINDOWS:
                        subprocess.run(["taskkill", "/F", "/PID", str(child_pid)], 
                                      capture_output=True, timeout=10)
                    else:
                        os.kill(child_pid, signal.SIGTERM)
                except Exception:
                    pass
        time.sleep(0.2)
    
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], 
                          capture_output=True, timeout=10)
            time.sleep(0.5)
            try:
                os.kill(pid, 0)
                return False
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
        else:
            own_pgrp = os.getpgrp()
            pgid = None
            try:
                cand_pgid = os.getpgid(pid)
                if cand_pgid != own_pgrp:
                    pgid = cand_pgid
            except ProcessLookupError:
                return _pid_gone(pid)
            except OSError:
                pgid = None

            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    return _pid_gone(pid)
            else:
                os.kill(pid, signal.SIGTERM)
            
            for _ in range(30):
                time.sleep(0.1)
                if _pid_gone(pid):
                    return True

            if _is_zombie(pid):
                return _pid_gone(pid)
            if not is_llama_server(pid):
                return _pid_gone(pid)

            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    return _pid_gone(pid)
            else:
                os.kill(pid, signal.SIGKILL)
            time.sleep(0.5)
            return _pid_gone(pid)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    except subprocess.TimeoutExpired:
        return False


def _port_accepting(port):
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0
    finally:
        sock.close()


_mcp_starting = False


def start_mcp_server():
    """Start the MCP server process; returns False (with a clear log line) if it dies at launch."""
    global _mcp_process, _mcp_starting

    with _mcp_lock:
        if _mcp_process and _mcp_process.poll() is None:
            print("[mcp] MCP server already running")
            return True
        if _mcp_starting:
            print("[mcp] MCP server is already starting")
            return False
        _mcp_starting = True

    try:
        import config
        mcp_port = config.get_mcp_port()
        if mcp_port == config.get_ws_port():
            print(f"[mcp] ERROR: MCP port {mcp_port} equals the WebSocket telemetry port; "
                  f"set MCP_PORT or WS_PORT to different values. MCP not started.")
            return False

        if _port_accepting(mcp_port):
            print(f"[mcp] ERROR: port {mcp_port} is already in use; set MCP_PORT to a free port. MCP not started.")
            return False

        mcp_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")
        config._ensure_log_dir()
        log_path = os.path.join(config.LOG_DIR, "mcp.log")
        env = {**os.environ, "MCP_PORT": str(mcp_port)}
        env["PYTHONPATH"] = os.pathsep.join([env.get("PYTHONPATH", "")] + sys.path)
        # Point MCP at the real HTTP port, and let it authenticate when a management key is set
        env.setdefault("MAIN_SERVER_URL", f"http://localhost:{(config._CONFIG or {}).get('serverPort', 8002)}")
        if (config._CONFIG or {}).get("managementApiKey"):
            env.setdefault("MCP_AUTH_TOKEN", str(config._CONFIG["managementApiKey"]))
        with open(log_path, "ab") as log_file:
            proc = subprocess.Popen(
                [sys.executable, mcp_script],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )

        deadline = time.monotonic() + 6.0  # the MCP SDK takes a few seconds to import
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = read_last_lines(log_path, 5).strip()
                print(f"[mcp] ERROR: MCP server exited at startup (code {proc.returncode}); "
                      f"port {mcp_port} may be in use. Last log lines:\n{tail}")
                return False
            if _port_accepting(mcp_port):
                break
            time.sleep(0.1)
        else:
            print(f"[mcp] WARNING: MCP server is running but not accepting connections on port "
                  f"{mcp_port} after 6s; check {log_path}")

        with _mcp_lock:
            _mcp_process = proc
        print(f"[mcp] Started MCP server with PID {proc.pid} on port {mcp_port}")
        return True
    except Exception as e:
        print(f"[mcp] Failed to start MCP server: {e}")
        return False
    finally:
        with _mcp_lock:
            _mcp_starting = False


def stop_mcp_server():
    """Stop the MCP server process."""
    global _mcp_process
    
    with _mcp_lock:
        if _mcp_process:
            try:
                _mcp_process.terminate()
                try:
                    _mcp_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _mcp_process.kill()
                    _mcp_process.wait()
                print("[mcp] MCP server stopped")
            except Exception as e:
                print(f"[mcp] Error stopping MCP server: {e}")
            finally:
                _mcp_process = None


def _stop_all_model_processes():
    """Stop all model processes and close their log handles."""
    with _proc_lock:
        items = list(_model_processes.items())
        _model_processes.clear()

    for model_id, proc_info in items:
        try:
            proc = proc_info if hasattr(proc_info, "poll") else proc_info.get("process")
            if proc and proc.poll() is None:
                if not IS_WINDOWS:
                    try:
                        pgid = os.getpgid(proc.pid)
                        if pgid != os.getpgrp():
                            os.killpg(pgid, signal.SIGTERM)
                        else:
                            proc.terminate()
                    except OSError:
                        proc.terminate()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if not IS_WINDOWS:
                        try:
                            pgid = os.getpgid(proc.pid)
                            if pgid != os.getpgrp():
                                os.killpg(pgid, signal.SIGKILL)
                            else:
                                proc.kill()
                        except OSError:
                            proc.kill()
                    else:
                        proc.kill()
                    proc.wait(timeout=2)
        except Exception as e:
            print(f"[cleanup] Error stopping process for {model_id}: {e}")

    with _active_processes_lock:
        _active_processes.clear()

    _close_all_log_handles()


def _close_all_log_handles():
    """Close all log file handles."""
    global _log_handles
    
    with _log_lock:
        for handle in _log_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        _log_handles.clear()


# ─── WebSocket Handler ─────────────────────────────────────────────────────
# This will be handled in telemetry.py