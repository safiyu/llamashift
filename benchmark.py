#!/usr/bin/env python3
"""
Built-in benchmark & smoke-test runner for llama-shift.

Runs standardized streaming prompts against a configured model (cold-starting
it if needed via proxy.ensure_model_running), samples peak GPU telemetry while
generating, parses llama.cpp `timings` / OpenAI `usage` metrics, and persists
recent run history atomically in LOG_DIR/benchmarks.json.
"""

import http.client
import json
import os
import tempfile
import threading
import time

_LONG_PASSAGE = (
    "Distributed systems require careful coordination between independent nodes "
    "communicating over unreliable networks. Consensus protocols, idempotent APIs, "
    "backpressure, circuit breakers, and bounded timeouts prevent cascading failures "
    "when latency spikes or workers restart unexpectedly. "
) * 30  # ~1,500+ tokens for prefill benchmarking

BENCHMARK_PRESETS = {
    "quick": {
        "label": "Quick Smoke (128 tok)",
        "description": "Fast smoke test measuring TTFT and decode throughput.",
        "default_max_tokens": 128,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Briefly explain how TCP congestion control adapts to packet loss "
                    "using slow start and congestion avoidance. Keep the answer concise."
                ),
            }
        ],
    },
    "standard": {
        "label": "Standard (256 tok)",
        "description": "Balanced coding and technical explanation benchmark.",
        "default_max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a clean Python function implementing an LRU cache with O(1) "
                    "get and put operations using collections.OrderedDict. Include a "
                    "brief explanation of thread-safety considerations and edge cases "
                    "such as zero capacity and updating existing keys."
                ),
            }
        ],
    },
    "long_prefill": {
        "label": "Long Prefill (2k prompt)",
        "description": "Measures prompt-processing (prefill) speed on a long context.",
        "default_max_tokens": 128,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Read the following technical notes carefully and summarize the "
                    "core reliability principles in five concise bullet points:\n\n"
                    f"{_LONG_PASSAGE}"
                ),
            }
        ],
    },
}

_MAX_HISTORY_PER_MODEL = 20
_bench_lock = threading.Lock()
_active_benchmarks = set()


class BenchmarkConflictError(Exception):
    """Raised when a benchmark is already running for the requested model."""


def get_presets_info():
    """Return UI-safe preset metadata (without bulky prompt text)."""
    return {
        key: {
            "id": key,
            "label": spec["label"],
            "description": spec["description"],
            "default_max_tokens": spec["default_max_tokens"],
        }
        for key, spec in BENCHMARK_PRESETS.items()
    }


def _benchmark_file_path():
    import config
    config._ensure_log_dir()
    return os.path.join(config.LOG_DIR, "benchmarks.json")


def _load_all_unlocked():
    path = _benchmark_file_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_all_unlocked(data):
    path = _benchmark_file_path()
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=".benchmarks.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(data, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _save_benchmark_result(model_id, result):
    with _bench_lock:
        data = _load_all_unlocked()
        history = data.get(model_id)
        if not isinstance(history, list):
            history = []
        history.insert(0, result)
        data[model_id] = history[:_MAX_HISTORY_PER_MODEL]
        _save_all_unlocked(data)


def get_all_benchmarks():
    """Return dict mapping model_id -> list of recent benchmark runs (newest first)."""
    with _bench_lock:
        return _load_all_unlocked()


def get_model_benchmarks(model_id):
    """Return recent benchmark runs for *model_id* (newest first)."""
    with _bench_lock:
        data = _load_all_unlocked()
        runs = data.get(model_id)
        return list(runs) if isinstance(runs, list) else []


def get_latest_benchmark(model_id):
    """Return the most recent benchmark result for *model_id*, or None."""
    runs = get_model_benchmarks(model_id)
    return runs[0] if runs else None


def _detect_vendor(model_cfg):
    gpu_str = str(model_cfg.get("gpu", "")).lower()
    devices = [str(d).lower() for d in (model_cfg.get("devices") or [])]
    bin_path = str(model_cfg.get("binaryPath", "")).lower()
    if "nvidia" in gpu_str or "rtx" in gpu_str or any("cuda" in d for d in devices) or "cuda" in bin_path:
        return "nvidia"
    if "amd" in gpu_str or "radeon" in gpu_str or any("rocm" in d or "hip" in d for d in devices) or "rocm" in bin_path:
        return "amd"
    return None


def _sample_gpu_peaks(vendor, stop_event, peaks, interval=0.4):
    from process import get_gpu_telemetry

    def _record():
        try:
            tele = get_gpu_telemetry() or {}
        except Exception:
            return
        candidates = []
        if vendor and isinstance(tele.get(vendor), dict):
            candidates.append(tele[vendor])
        else:
            for v in ("nvidia", "amd"):
                if isinstance(tele.get(v), dict):
                    candidates.append(tele[v])
        for gpu in candidates:
            used = float(gpu.get("mem_used") or 0.0)
            total = float(gpu.get("mem_total") or 0.0)
            temp = float(gpu.get("temp") or 0.0)
            power = float(gpu.get("power") or 0.0)
            if used > peaks["peak_vram_mib"]:
                peaks["peak_vram_mib"] = used
            if total > peaks["vram_total_mib"]:
                peaks["vram_total_mib"] = total
            if temp > peaks["peak_temp_c"]:
                peaks["peak_temp_c"] = temp
            if power > peaks["peak_power_w"]:
                peaks["peak_power_w"] = power

    _record()
    while not stop_event.wait(interval):
        _record()
    _record()


def run_benchmark(model_id, preset="quick", max_tokens=None):
    """Run a standardized streaming benchmark against *model_id* and persist results."""
    import config
    import process
    import proxy
    import telemetry

    if not model_id or model_id not in config.MODELS:
        raise ValueError(f"Unknown model id: {model_id!r}")
    if preset not in BENCHMARK_PRESETS:
        raise ValueError(
            f"Invalid preset {preset!r}. Must be one of: {', '.join(BENCHMARK_PRESETS)}"
        )

    spec = BENCHMARK_PRESETS[preset]
    if max_tokens is None:
        max_tok = spec["default_max_tokens"]
    else:
        max_tok = max(16, min(int(max_tokens), 2048))

    with _bench_lock:
        if model_id in _active_benchmarks:
            raise BenchmarkConflictError(f"Benchmark already running for model '{model_id}'")
        _active_benchmarks.add(model_id)

    try:
        telemetry.schedule_ws_broadcast({
            "type": "benchmark",
            "status": "running",
            "model": model_id,
            "preset": preset,
        })

        model_cfg = dict(config.MODELS[model_id])
        port = proxy.ensure_model_running(model_id, model_cfg)

        if not process.try_begin_request(port, model_id):
            raise RuntimeError(f"Model '{model_id}' is currently swapping on port {port}")

        vendor = _detect_vendor(model_cfg)
        peaks = {
            "peak_vram_mib": 0.0,
            "vram_total_mib": 0.0,
            "peak_temp_c": 0.0,
            "peak_power_w": 0.0,
        }
        stop_sampler = threading.Event()
        sampler = threading.Thread(
            target=_sample_gpu_peaks,
            args=(vendor, stop_sampler, peaks),
            daemon=True,
            name=f"bench-gpu-{model_id}",
        )

        payload = {
            "model": model_id,
            "messages": spec["messages"],
            "max_tokens": max_tok,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": False,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        upstream_key = (config._CONFIG or {}).get("upstreamApiKey")
        if upstream_key:
            headers["Authorization"] = f"Bearer {upstream_key}"

        chunk_tokens = 0
        usage = {}
        timings = {}
        t_first_token = None
        conn = None
        t_start = time.monotonic()

        try:
            sampler.start()
            conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=180)
            conn.request("POST", "/chat/completions", body=body, headers=headers)
            resp = conn.getresponse()
            if resp.status >= 400:
                err_body = resp.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"Upstream returned HTTP {resp.status}: {err_body}")

            buf = b""
            while True:
                chunk = resp.read1(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(evt.get("usage"), dict):
                        usage = evt["usage"]
                    if isinstance(evt.get("timings"), dict):
                        timings = evt["timings"]
                    choices = evt.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content")
                        if piece:
                            if t_first_token is None:
                                t_first_token = time.monotonic()
                            chunk_tokens += 1

            # Handle trailing SSE line without newline
            if buf.strip():
                line = buf.decode("utf-8", errors="replace").strip()
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str and data_str != "[DONE]":
                        try:
                            evt = json.loads(data_str)
                            if isinstance(evt.get("usage"), dict):
                                usage = evt["usage"]
                            if isinstance(evt.get("timings"), dict):
                                timings = evt["timings"]
                        except json.JSONDecodeError:
                            pass
        finally:
            t_end = time.monotonic()
            stop_sampler.set()
            if sampler.is_alive():
                sampler.join(timeout=2.0)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            process.end_request(port)
            process.touch_model_activity(model_id, port)

        total_ms = (t_end - t_start) * 1000.0
        if t_first_token is not None:
            ttft_ms = (t_first_token - t_start) * 1000.0
        elif timings.get("prompt_ms") is not None:
            ttft_ms = float(timings["prompt_ms"])
        else:
            ttft_ms = total_ms

        prompt_text = " ".join(m.get("content", "") for m in spec["messages"])
        est_prompt_tokens = max(1, int(len(prompt_text.split()) * 1.3))
        prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or est_prompt_tokens)
        completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or chunk_tokens)

        if timings.get("prompt_per_second") is not None and float(timings["prompt_per_second"]) > 0:
            prefill_tps = float(timings["prompt_per_second"])
        elif ttft_ms > 0:
            prefill_tps = prompt_tokens / (ttft_ms / 1000.0)
        else:
            prefill_tps = 0.0

        if timings.get("predicted_per_second") is not None and float(timings["predicted_per_second"]) > 0:
            decode_tps = float(timings["predicted_per_second"])
        elif t_first_token is not None and completion_tokens > 0:
            decode_elapsed = max(t_end - t_first_token, 1e-3)
            decode_tps = completion_tokens / decode_elapsed
        else:
            decode_tps = 0.0

        result = {
            "model": model_id,
            "preset": preset,
            "preset_label": spec["label"],
            "timestamp": time.time(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": round(ttft_ms, 1),
            "total_ms": round(total_ms, 1),
            "prefill_tps": round(prefill_tps, 2),
            "decode_tps": round(decode_tps, 2),
            "peak_vram_mib": round(peaks["peak_vram_mib"], 1),
            "vram_total_mib": round(peaks["vram_total_mib"], 1),
            "peak_temp_c": round(peaks["peak_temp_c"], 1),
            "peak_power_w": round(peaks["peak_power_w"], 1),
            "ctx_size": model_cfg.get("ctxSize"),
            "kv_quant": model_cfg.get("kvQuant") or "f16",
            "n_gpu_layers": model_cfg.get("nGpuLayers"),
            "devices": list(model_cfg.get("devices") or []),
            "source": "timings" if timings else "sse_fallback",
        }

        _save_benchmark_result(model_id, result)
        telemetry.schedule_ws_broadcast({
            "type": "benchmark",
            "status": "complete",
            "model": model_id,
            "result": result,
        })
        telemetry.schedule_immediate_telemetry()
        return result
    except Exception as e:
        telemetry.schedule_ws_broadcast({
            "type": "benchmark",
            "status": "error",
            "model": model_id,
            "error": str(e),
        })
        raise
    finally:
        with _bench_lock:
            _active_benchmarks.discard(model_id)
