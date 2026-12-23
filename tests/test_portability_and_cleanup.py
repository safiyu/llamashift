"""Tests for generic defaults, configurable origins, macOS host/Metal telemetry, multi-GPU telemetry, and downloader CLI."""
import importlib.util
import io
import json
import os
import subprocess

import pytest

import api
import config
import process
from api import SwitcherAPIHandler


class _MockHandler(SwitcherAPIHandler):
    def __init__(self, headers=None, command="POST", path="/", body=b""):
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


def test_allowed_origins_config_and_env(monkeypatch):
    monkeypatch.delenv("LLAMASHIFT_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setitem(config._CONFIG, "allowedOrigins", ["https://ui.example.com/", " http://localhost:3000 "])
    origins = config.get_allowed_origins()
    assert origins == {"https://ui.example.com", "http://localhost:3000"}

    monkeypatch.setenv("LLAMASHIFT_ALLOWED_ORIGINS", "http://127.0.0.1:5173/, http://dev.local:8080")
    origins = config.get_allowed_origins()
    assert "http://127.0.0.1:5173" in origins
    assert "http://dev.local:8080" in origins
    assert "https://ui.example.com" in origins


def test_csrf_rejects_hardcoded_9007_unless_allowed(monkeypatch):
    monkeypatch.delenv("LLAMASHIFT_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setitem(config._CONFIG, "allowedOrigins", [])

    h_blocked = _MockHandler(
        headers={"Origin": "http://localhost:9007", "Host": "localhost:8002", "Content-Type": "application/json"},
        path="/api/stop_all",
    )
    assert h_blocked._csrf_ok("/api/stop_all") is False
    assert h_blocked.sent[0][0] == 403

    monkeypatch.setitem(config._CONFIG, "allowedOrigins", ["http://localhost:9007"])
    h_allowed = _MockHandler(
        headers={"Origin": "http://localhost:9007", "Host": "localhost:8002", "Content-Type": "application/json"},
        path="/api/stop_all",
    )
    assert h_allowed._csrf_ok("/api/stop_all") is True


def test_build_cmd_defaults_to_cpu0_when_devices_missing():
    cmd_args, _ = api.SwitcherAPIHandler._build_cmd(
        {"filename": "test.gguf", "ctxSize": 4096, "nParallel": 1, "nGpuLayers": 0},
        "/usr/local/bin/llama-server",
        "~/models",
        9000,
    )
    dev_idx = cmd_args.index("--device")
    assert cmd_args[dev_idx + 1] == "CPU0"


def test_macos_get_host_stats(monkeypatch):
    monkeypatch.setattr(process, "IS_LINUX", False)
    monkeypatch.setattr(process, "IS_WINDOWS", False)
    monkeypatch.setattr(process, "IS_MACOS", True)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(os, "getloadavg", lambda: (1.5, 1.25, 0.9), raising=False)

    fake_vm_stat = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             400000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages wired down:                         150000.
Pages occupied by compressor:              50000.
"""

    def fake_run(cmd, *args, **kwargs):
        if cmd == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Apple M3 Max\n", stderr="")
        if cmd == ["sysctl", "-n", "hw.memsize"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=str(36 * 1024 * 1024 * 1024) + "\n", stderr="")
        if cmd == ["vm_stat"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=fake_vm_stat, stderr="")
        if cmd == ["sysctl", "-n", "vm.swapusage"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="total = 1024.00M  used = 512.00M  free = 512.00M\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    stats = process.get_host_stats()
    assert stats["cpu_model"] == "Apple M3 Max"
    assert stats["cpu_count"] == 12
    assert stats["load_avg_1m"] == 1.5
    assert stats["mem_total"] == 36 * 1024
    # (400000 + 150000 + 50000) * 16384 / (1024*1024) = 9375 MiB
    assert stats["mem_used"] == 9375
    # (200000 + 50000) * 16384 / (1024*1024) = 3906 MiB
    assert stats["mem_cached"] == 3906
    assert stats["swap_used"] == 512


def test_multi_gpu_nvidia_and_amd_telemetry(monkeypatch):
    monkeypatch.setattr(process, "IS_WINDOWS", False)
    monkeypatch.setattr(process, "IS_MACOS", False)
    process._cached_amd_gpu_names.clear()

    fake_nvidia = (
        "0, NVIDIA RTX 4090, 61, 72, 16384, 24564, 310.5\n"
        "1, NVIDIA RTX 4060, 48, 25, 2048, 8188, 45.2\n"
    )
    fake_amd_metric = json.dumps({
        "gpu_data": [
            {
                "gpu": 0,
                "temperature": {"edge": {"value": 44, "unit": "C"}},
                "usage": {"gfx_activity": {"value": 10, "unit": "%"}},
                "power": {"socket_power": {"value": 18, "unit": "W"}},
                "mem_usage": {"used_vram": {"value": 512, "unit": "MB"}, "total_vram": {"value": 2048, "unit": "MB"}},
            },
            {
                "gpu": 1,
                "temperature": {"edge": {"value": 59, "unit": "C"}},
                "usage": {"gfx_activity": {"value": 85, "unit": "%"}},
                "power": {"socket_power": {"value": 195, "unit": "W"}},
                "mem_usage": {"used_vram": {"value": 20480, "unit": "MB"}, "total_vram": {"value": 32624, "unit": "MB"}},
            },
        ]
    })
    fake_amd_static = json.dumps({
        "gpu_data": [
            {"gpu": 0, "asic": {"market_name": "AMD iGPU"}},
            {"gpu": 1, "asic": {"market_name": "AMD Discrete GPU"}},
        ]
    })

    def fake_run(cmd, *args, **kwargs):
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout=fake_nvidia, stderr="")
        if cmd[0] == "amd-smi" and "metric" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=fake_amd_metric, stderr="")
        if cmd[0] == "amd-smi" and "static" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=fake_amd_static, stderr="")
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", fake_run)
    tele = process.get_gpu_telemetry()

    assert len(tele["gpus"]) == 4
    assert tele["nvidia"]["name"] == "NVIDIA RTX 4090"
    # Discrete AMD GPU (larger VRAM) sorted first as primary
    assert tele["amd"]["name"] == "AMD Discrete GPU"
    assert tele["amd"]["mem_total"] == 32624.0


def test_download_model_supports_generic_repo_and_file():
    script_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "download_model.py")
    spec = importlib.util.spec_from_file_location("download_model", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod.build_parser()
    args = parser.parse_args(["--repo", "org/MyModel-GGUF", "--file", "quant/model-Q4_K_M.gguf", "--file", "mmproj.gguf"])
    repo_id, subdir, files, desc = mod.resolve_download_spec(args)
    assert repo_id == "org/MyModel-GGUF"
    assert subdir == "MyModel-GGUF"
    assert files == [("quant/model-Q4_K_M.gguf", "model-Q4_K_M.gguf"), ("mmproj.gguf", "mmproj.gguf")]
    assert "org/MyModel-GGUF" in desc

    with pytest.raises(ValueError, match="--file is required"):
        mod.resolve_download_spec(parser.parse_args(["--repo", "org/MyModel-GGUF"]))
