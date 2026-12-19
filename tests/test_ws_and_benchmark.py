"""Tests for WebSocket telemetry payload helpers and the built-in benchmark runner."""
import http.client
import io
import json
import os
import threading
import time

import pytest

import api
import benchmark
import config
import process
import proxy
import telemetry
from api import SwitcherAPIHandler


class _MockHandler(SwitcherAPIHandler):
    def __init__(self, headers=None, command="GET", path="/", body=b""):
        self.headers = headers or {}
        self.command = command
        self.path = path
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.sent = []

    def send_json_response(self, data, code=200):
        self.sent.append((code, data))

    def send_error_response(self, code, message, extra=None):
        self.sent.append((code, {"error": message, **(extra or {})}))

    def send_response(self, code, message=None):
        self._raw_status = code

    def send_header(self, key, val):
        pass

    def end_headers(self):
        pass


@pytest.fixture
def models(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path / "logs"))
    os.makedirs(config.LOG_DIR, exist_ok=True)

    def _set(d, mode="single_port", master_port=19000):
        monkeypatch.setitem(config._CONFIG, "models", dict(d))
        monkeypatch.setitem(config._CONFIG, "mode", mode)
        monkeypatch.setitem(config._CONFIG, "masterPort", master_port)
        with config._models_lock:
            config.invalidate_models_cache()
    return _set


def test_build_telemetry_payload_shape(models, monkeypatch):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001, "ctxSize": 4096}})
    monkeypatch.setattr(process, "get_host_stats", lambda: {"cpu_load": 1.2, "mem_used": 1000, "mem_total": 8000, "mem_pct": 12.5})
    monkeypatch.setattr(process, "get_gpu_telemetry", lambda: {"nvidia": None, "amd": {"name": "RX", "mem_used": 100, "mem_total": 16000, "temp": 45, "util": 10, "power": 50}})
    monkeypatch.setattr(process, "get_running_servers", lambda: {})
    monkeypatch.setattr(process, "_cleanup_stale_tracked_processes", lambda: [])

    payload = telemetry.build_telemetry_payload()
    assert payload["type"] == "telemetry"
    assert payload["status"]["masterPort"] == 19000
    assert payload["host"]["cpu_load"] == 1.2
    assert payload["gpu"]["amd"]["name"] == "RX"
    assert payload["status"]["models"][0]["id"] == "m1"
    assert "lastBenchmark" in payload["status"]["models"][0]


def test_benchmark_run_with_timings_and_persistence(models, monkeypatch):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001, "ctxSize": 8192, "gpu": "AMD ROCm", "devices": ["ROCm0"]}})
    monkeypatch.setattr(proxy, "ensure_model_running", lambda mid, cfg: 19000)
    monkeypatch.setattr(process, "get_gpu_telemetry", lambda: {
        "nvidia": None,
        "amd": {"mem_used": 12288.0, "mem_total": 24576.0, "temp": 68.0, "power": 210.0},
    })

    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
        b'data: {"usage":{"prompt_tokens":42,"completion_tokens":16},"timings":{"prompt_n":42,"prompt_ms":120.5,"prompt_per_second":348.5,"predicted_n":16,"predicted_ms":400.0,"predicted_per_second":40.0}}\n\n',
        b'data: [DONE]\n\n',
    ]

    class FakeResp:
        status = 200
        def __init__(self):
            self._idx = 0
        def read1(self, n):
            if self._idx >= len(sse_lines):
                return b""
            chunk = sse_lines[self._idx]
            self._idx += 1
            return chunk
        def read(self):
            return b""

    class FakeConn:
        def __init__(self, host, port, timeout=None):
            pass
        def request(self, method, path, body=None, headers=None):
            assert method == "POST" and path == "/chat/completions"
            parsed = json.loads(body.decode("utf-8"))
            assert parsed["cache_prompt"] is False
            assert parsed["stream"] is True
        def getresponse(self):
            return FakeResp()
        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", FakeConn)

    result = benchmark.run_benchmark("m1", preset="quick", max_tokens=64)
    assert result["model"] == "m1"
    assert result["source"] == "timings"
    assert result["decode_tps"] == 40.0
    assert result["prefill_tps"] == 348.5
    assert result["prompt_tokens"] == 42
    assert result["completion_tokens"] == 16
    assert result["peak_vram_mib"] == 12288.0
    assert result["peak_temp_c"] == 68.0
    assert result["peak_power_w"] == 210.0

    # Persisted cleanly
    latest = benchmark.get_latest_benchmark("m1")
    assert latest is not None and latest["decode_tps"] == 40.0
    assert len(benchmark.get_model_benchmarks("m1")) == 1


def test_benchmark_sse_fallback_and_conflict(models, monkeypatch):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001, "ctxSize": 4096}})
    monkeypatch.setattr(proxy, "ensure_model_running", lambda mid, cfg: 19000)
    monkeypatch.setattr(process, "get_gpu_telemetry", lambda: {"nvidia": None, "amd": None})

    entered = threading.Event()
    release = threading.Event()

    class SlowResp:
        status = 200
        def __init__(self):
            self._step = 0
        def read1(self, n):
            self._step += 1
            if self._step == 1:
                entered.set()
                release.wait(timeout=5)
                return b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            if self._step == 2:
                time.sleep(0.02)
                return b'data: {"choices":[{"delta":{"content":"B"}}]}\n\n'
            return b""

    class FakeConn:
        def __init__(self, host, port, timeout=None):
            pass
        def request(self, *a, **k):
            pass
        def getresponse(self):
            return SlowResp()
        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", FakeConn)

    holder = {}
    t = threading.Thread(target=lambda: holder.setdefault("res", benchmark.run_benchmark("m1", preset="quick")))
    t.start()
    assert entered.wait(timeout=5)
    with pytest.raises(benchmark.BenchmarkConflictError):
        benchmark.run_benchmark("m1", preset="quick")
    release.set()
    t.join(timeout=5)

    res = holder["res"]
    assert res["source"] == "sse_fallback"
    assert res["completion_tokens"] == 2
    assert res["decode_tps"] > 0


def test_api_benchmark_routes_and_auth(models, monkeypatch):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001}})
    monkeypatch.setattr(benchmark, "run_benchmark", lambda mid, preset="quick", max_tokens=None: {
        "model": mid, "preset": preset, "decode_tps": 55.5, "prefill_tps": 400.0,
        "ttft_ms": 100.0, "peak_vram_mib": 8192.0,
    })

    h_get = _MockHandler(command="GET", path="/api/benchmarks?model=m1")
    h_get.handle_api_benchmarks({"model": ["m1"]})
    assert h_get.sent[0][0] == 200
    assert "quick" in h_get.sent[0][1]["presets"]

    h_bad = _MockHandler(command="POST", path="/api/benchmark")
    h_bad.handle_api_benchmark({"model": "missing", "preset": "quick"})
    assert h_bad.sent[0][0] == 400

    h_bad_preset = _MockHandler(command="POST", path="/api/benchmark")
    h_bad_preset.handle_api_benchmark({"model": "m1", "preset": "unknown"})
    assert h_bad_preset.sent[0][0] == 400

    body = json.dumps({"model": "m1", "preset": "quick"}).encode("utf-8")
    h_ok = _MockHandler(
        headers={"Content-Length": str(len(body)), "Content-Type": "application/json"},
        command="POST",
        path="/api/benchmark",
        body=body,
    )
    h_ok.do_POST()
    assert h_ok.sent[0][0] == 200
    assert h_ok.sent[0][1]["result"]["decode_tps"] == 55.5

    # Auth enforcement
    monkeypatch.setitem(config._CONFIG, "managementApiKey", "topsecret")
    h_unauth = _MockHandler(
        headers={"Content-Length": str(len(body)), "Content-Type": "application/json"},
        command="POST",
        path="/api/benchmark",
        body=body,
    )
    h_unauth.do_POST()
    assert h_unauth._raw_status == 401
    assert h_unauth.sent == []
