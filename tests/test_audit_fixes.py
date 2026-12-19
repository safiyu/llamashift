"""Targeted regression tests for the codebase audit fixes."""
import io
import json
import os
import struct
import threading
import urllib.parse
from http.client import IncompleteRead

import pytest

import api
import config
import downloader
import process
import proxy
import vram
from api import SwitcherAPIHandler


class _MockHandler(SwitcherAPIHandler):
    def __init__(self, headers=None, command="POST", path="/", body=b""):
        self.headers = headers or {}
        self.command = command
        self.path = path
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.sent = []
        self._raw_status = None
        self._raw_headers = {}

    def send_json_response(self, data, code=200):
        self.sent.append((code, data))

    def send_error_response(self, code, message, extra=None):
        self.sent.append((code, {"error": message, **(extra or {})}))

    def send_response(self, code, message=None):
        self._raw_status = code

    def send_header(self, key, val):
        self._raw_headers[key] = val

    def end_headers(self):
        pass


@pytest.fixture
def models(monkeypatch):
    def _set(d, mode="single_port", master_port=19000):
        monkeypatch.setitem(config._CONFIG, "models", dict(d))
        monkeypatch.setitem(config._CONFIG, "mode", mode)
        monkeypatch.setitem(config._CONFIG, "masterPort", master_port)
        with config._models_lock:
            config.invalidate_models_cache()
    return _set


# ─── config.py ─────────────────────────────────────────────────────────────

def test_load_config_never_overwrites_corrupt_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    tpl_file = tmp_path / "config.json.template"
    cfg_file.write_text("{corrupt json", encoding="utf-8")
    tpl_file.write_text('{"mode": "multi_port", "models": {"tpl": {}}}', encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(config, "CONFIG_TEMPLATE", str(tpl_file))

    config.load_config()
    assert cfg_file.read_text(encoding="utf-8") == "{corrupt json"


def test_save_config_atomic_and_returns_true(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_FILE", str(cfg_file))
    assert config.save_config({"mode": "multi_port", "models": {}}) is True
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["mode"] == "multi_port"
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_reload_config_updates_in_place_and_keeps_log_dir(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"appName": "../escape", "mode": "multi_port", "models": {}}))
    monkeypatch.setattr(config, "CONFIG_FILE", str(cfg_file))
    ref = config._CONFIG
    config.reload_config()
    assert config._CONFIG is ref
    assert config._CONFIG["mode"] == "multi_port"
    assert config.LOG_DIR is not None
    assert "escape" not in config.LOG_DIR


# ─── api.py ────────────────────────────────────────────────────────────────

def test_csrf_blocks_text_plain_and_cross_site_origin():
    h_plain = _MockHandler(headers={"Content-Type": "text/plain"}, command="POST", path="/api/stop_all")
    assert h_plain._csrf_ok("/api/stop_all") is False
    assert h_plain.sent[0][0] == 415

    h_origin = _MockHandler(
        headers={"Origin": "https://evil.example", "Host": "localhost:8002"},
        command="POST",
        path="/api/stop_all",
    )
    assert h_origin._csrf_ok("/api/stop_all") is False
    assert h_origin.sent[0][0] == 403

    h_same = _MockHandler(
        headers={"Origin": "http://192.168.1.10:8002", "Host": "192.168.1.10:8002", "Content-Type": "application/json"},
        command="POST",
        path="/api/stop_all",
    )
    assert h_same._csrf_ok("/api/stop_all") is True


def test_serve_static_blocks_sibling_prefix(tmp_path, monkeypatch):
    static_dir = tmp_path / "static"
    sibling_dir = tmp_path / "static_secret"
    static_dir.mkdir()
    sibling_dir.mkdir()
    (sibling_dir / "secret.txt").write_text("SECRET")
    monkeypatch.setattr(api, "STATIC_DIR", str(static_dir))

    h = _MockHandler(command="GET", path="/../static_secret/secret.txt")
    h.serve_static("/../static_secret/secret.txt")
    assert h.sent[0][0] == 403


def test_delete_model_blocks_relative_traversal_and_non_model_abs(models, tmp_path, monkeypatch):
    data_dir = tmp_path / "models"
    data_dir.mkdir()
    secret = tmp_path / "important.txt"
    secret.write_text("keep me")
    monkeypatch.setitem(config._CONFIG, "dataDir", str(data_dir))
    monkeypatch.setattr(config, "save_config", lambda cfg: True)
    monkeypatch.setattr(process, "get_running_servers", lambda: {})

    models({
        "rel": {"id": "rel", "name": "Rel", "filename": "../important.txt", "port": 19001},
        "abs": {"id": "abs", "name": "Abs", "filename": str(secret), "port": 19002},
    })

    h1 = _MockHandler(command="DELETE", path="/api/models?model=rel&delete_file=true")
    h1.do_DELETE()
    assert h1.sent[0][0] == 200 and h1.sent[0][1]["file_deleted"] is False
    assert secret.exists()

    h2 = _MockHandler(command="DELETE", path="/api/models?model=abs&delete_file=true")
    h2.do_DELETE()
    assert h2.sent[0][0] == 200 and h2.sent[0][1]["file_deleted"] is False
    assert secret.exists()


def test_empty_config_raw_rejected(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"mode": "single_port", "models": {}}')
    monkeypatch.setattr(api, "CONFIG_FILE", str(cfg_file))

    h = _MockHandler(headers={"Content-Length": "0"}, command="POST", path="/api/config/raw", body=b"")
    h.do_POST()
    assert h.sent[0][0] == 400
    assert json.loads(cfg_file.read_text())["mode"] == "single_port"


def test_logs_validates_lines_param(models):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001}})
    h = _MockHandler(command="GET")
    h.handle_api_logs({"model": ["m1"], "lines": ["abc"]})
    assert h.sent[0][0] == 400


def test_put_model_coerces_port_and_updates_endpoint(models, monkeypatch):
    monkeypatch.setattr(config, "save_config", lambda cfg: True)
    monkeypatch.setattr(process, "get_running_servers", lambda: {})
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001, "endpoint": "http://localhost:19001/v1"}})

    payload = json.dumps({"port": "19055", "binaryPath": ""}).encode("utf-8")
    h = _MockHandler(
        headers={"Content-Length": str(len(payload)), "Content-Type": "application/json"},
        command="PUT",
        path="/api/models/m1",
        body=payload,
    )
    h.do_PUT()
    assert h.sent[0][0] == 200
    updated = config._CONFIG["models"]["m1"]
    assert updated["port"] == 19055
    assert updated["endpoint"] == "http://localhost:19055/v1"


# ─── process.py ────────────────────────────────────────────────────────────

def test_cmdline_matches_model_file_ignores_draft_and_substring():
    cmd = "/bin/llama-server --model /models/main.gguf --model-draft /models/draft.gguf --mmproj /models/mmproj.gguf --port 9000"
    assert process._cmdline_matches_model_file(cmd, "main.gguf") is True
    assert process._cmdline_matches_model_file(cmd, "draft.gguf") is False
    assert process._cmdline_matches_model_file(cmd, "mmproj.gguf") is False
    assert process._cmdline_matches_model_file(cmd, "in.gguf") is False


def test_process_matches_model_uses_master_port_in_single_port(models):
    models({"m1": {"id": "m1", "name": "M1", "filename": "m1.gguf", "port": 19001, "dedicated": False}},
           mode="single_port", master_port=19000)
    cmd = "/bin/llama-server --model /models/m1.gguf --port 19000"
    assert process._process_matches_model(cmd, config.MODELS["m1"], "m1") is True
    assert process._process_matches_model("/bin/llama-server --model /models/m1.gguf --port 190001",
                                          config.MODELS["m1"], "m1") is False


def test_versioned_swap_tokens():
    t1 = process.begin_swap(29999, "a")
    t2 = process.begin_swap(29999, "b")
    process.end_swap(29999, t1)  # stale token must NOT clear swap #2
    assert process.is_swapped_out(29999, "a") is True
    assert process.is_swapped_out(29999, "b") is False
    process.end_swap(29999, t2)
    assert process.is_swapped_out(29999, "a") is False


def test_parse_amdsmi_val_and_na_fallback():
    assert process._parse_amdsmi_val({"value": 25000, "unit": "mW"}) == 25.0
    assert process._parse_amdsmi_val("24 GiB") == 24 * 1024.0
    obj = {"edge": {"value": "N/A", "unit": "C"}, "hotspot": {"value": 64, "unit": "C"}}
    assert process._first_valid_amdsmi(obj, "edge", "hotspot") == {"value": 64, "unit": "C"}


def test_stop_all_model_processes_closes_log_handles():
    closed = []

    class FakeHandle:
        def close(self):
            closed.append(True)

    with process._log_lock:
        process._log_handles["__audit_test__"] = FakeHandle()
    process._stop_all_model_processes()
    assert closed == [True]
    assert "__audit_test__" not in process._log_handles


# ─── proxy.py ──────────────────────────────────────────────────────────────

def test_proxy_pipe_response_swallows_incomplete_read():
    class FakeResp:
        status = 200
        def __init__(self):
            self.n = 0
        def getheader(self, k, default=""):
            return "text/event-stream" if k == "Content-Type" else default
        def read1(self, n):
            self.n += 1
            if self.n == 1:
                return b"data: hi\n\n"
            raise IncompleteRead(b"partial")

    class FakeConn:
        closed = False
        def close(self):
            self.closed = True

    h = _MockHandler()
    conn = FakeConn()
    proxy._pipe_response(h, FakeResp(), conn)
    assert conn.closed is True
    assert h.sent == []  # must NOT send 502 after 200 headers
    assert b"data: hi" in h.wfile.getvalue()


def test_proxy_rejects_non_dict_json_and_maps_untokenize():
    h = _MockHandler()
    proxy.handle_completion_proxy(h, "/v1/chat/completions", b"[]")
    assert h._raw_status == 400
    assert proxy._normalize_upstream_path("/v1/untokenize") == "/detokenize"


# ─── vram.py ───────────────────────────────────────────────────────────────

def test_vram_int8_and_huge_array_bound(tmp_path):
    f = tmp_path / "bad.gguf"
    # GGUF v3 header + 1 KV entry of ARRAY of STRING with absurd length 2**50
    data = bytearray()
    data += struct.pack("<IIQQ", vram.GGUF_MAGIC, 3, 0, 1)
    key = b"bad.array"
    data += struct.pack("<Q", len(key)) + key
    data += struct.pack("<IIQ", vram._GGUF_T_ARRAY, vram._GGUF_T_STRING, 1 << 50)
    f.write_bytes(data)

    meta = vram.parse_gguf_metadata(str(f))
    assert meta["arch"] is None  # returned cleanly instead of hanging

    f2 = tmp_path / "int8.bin"
    f2.write_bytes(bytes([0xFF, 0x80, 0x7F]))
    r = vram._GGUFReader(str(f2))
    try:
        assert r.read_value(vram._GGUF_T_INT8) == -1
        assert r.read_value(vram._GGUF_T_INT8) == -128
        assert r.read_value(vram._GGUF_T_INT8) == 127
    finally:
        r.close()


def test_calculate_optimal_configuration_partial_ngl_uses_full_weight(monkeypatch):
    def fake_estimate(cfg, ctx_size=None, n_gpu_layers=None, kv_quant=None):
        n_layer = 40
        ngl = cfg.get("nGpuLayers", 99) if n_gpu_layers is None else n_gpu_layers
        frac = max(0.0, min(1.0, ngl / n_layer))
        weights = 20000.0 * frac
        kv = (4000.0 if kv_quant == "f16" else 1000.0) * frac
        overhead = 500.0
        return {
            "total_mib": weights + kv + overhead,
            "file_size_mib": 20000.0,
            "n_layer": n_layer,
            "n_gpu_layers": ngl,
            "metadata_complete": True,
            "breakdown": {"weights_mib": weights, "kv_cache_mib": kv, "overhead_mib": overhead},
        }

    monkeypatch.setattr(vram, "estimate_vram_usage", fake_estimate)
    # 5500 MiB free -> budget after 500 overhead = 5000 MiB -> ~9 layers out of 40 (NOT 20!)
    rec = vram.calculate_optimal_configuration({"nGpuLayers": 20}, 5500.0, 5500.0)
    assert rec["n_gpu_layers"] < 15
    assert rec["fits"] is True


# ─── downloader.py ─────────────────────────────────────────────────────────

def test_downloader_rejects_bad_repo_and_file_scheme(tmp_path):
    with pytest.raises(ValueError):
        downloader.list_repo_files("../../etc/passwd")
    with pytest.raises(ValueError):
        downloader.start_download("owner/repo", "m.gguf", target_dir=str(tmp_path), url="file:///etc/passwd")


def test_downloader_uses_lfs_oid(monkeypatch):
    monkeypatch.setattr(
        downloader,
        "_http_get_json",
        lambda url, timeout=20: [
            {"path": "Q4/model.gguf", "lfs": {"size": 123, "oid": "abc123def"}}
        ],
    )
    files = downloader.list_repo_files("owner/repo")
    assert files[0]["sha256"] == "abc123def"
    assert files[0]["filename"] == "model.gguf"


def test_downloader_premature_eof_does_not_commit_part(tmp_path, monkeypatch):
    import urllib.request

    class ShortResp:
        headers = {"Content-Length": "100"}
        def __init__(self):
            self._done = False
        def getcode(self):
            return 200
        def read(self, n):
            if self._done:
                return b""
            self._done = True
            return b"x" * 10
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60: ShortResp())
    target = str(tmp_path / "m.gguf")
    tid = "eof_test"
    with downloader._TASKS_LOCK:
        downloader._TASKS[tid] = {"task_id": tid, "cancelled": False, "status": "downloading"}
    downloader._download_worker(tid, "owner/repo", "m.gguf", "https://example.com/m.gguf",
                                None, str(tmp_path), target, False, None)
    assert not os.path.exists(target)
    assert downloader._TASKS[tid]["status"] == "error"


def test_insecure_bind_warning():
    import main

    msg = main._check_insecure_bind_warning("0.0.0.0", 9007, {})
    assert msg is not None
    assert "[WARN]" in msg
    assert "ERROR" not in msg
    assert "0.0.0.0:9007" in msg

    for safe_host in ("127.0.0.1", "localhost", "::1"):
        assert main._check_insecure_bind_warning(safe_host, 9007, {}) is None

    assert main._check_insecure_bind_warning("0.0.0.0", 9007, {"managementApiKey": "secret"}) is None


def test_register_model_assigns_unique_port(monkeypatch, tmp_path):
    import config
    import downloader
    import process

    saved = []
    monkeypatch.setattr(config, "save_config", lambda cfg: saved.append(dict(cfg)))
    monkeypatch.setattr(config, "get_server_port", lambda: 9007)
    monkeypatch.setattr(config, "get_ws_port", lambda: 9008)
    monkeypatch.setattr(config, "get_mcp_port", lambda: 28003)
    monkeypatch.setattr(process, "get_available_devices", lambda: [])

    fake_cfg = {
        "masterPort": 9000,
        "models": {
            "m1": {"port": 9000},
            "m2": {"port": 9001},
        },
    }
    monkeypatch.setattr(config, "_CONFIG", fake_cfg)
    mid_a = downloader._register_model(str(tmp_path), "alpha.gguf", "Alpha", "org/alpha")
    assert fake_cfg["models"][mid_a]["port"] == 9002
    assert fake_cfg["models"][mid_a]["endpoint"] == "http://localhost:9002/v1"

    fake_cfg2 = {
        "masterPort": 9006,
        "models": {
            "m1": {"port": 9006},
        },
    }
    monkeypatch.setattr(config, "_CONFIG", fake_cfg2)
    mid_b = downloader._register_model(str(tmp_path), "beta.gguf", "Beta", "org/beta")
    assert fake_cfg2["models"][mid_b]["port"] == 9009
    assert fake_cfg2["models"][mid_b]["endpoint"] == "http://localhost:9009/v1"
    assert len(saved) == 2


def test_models_import_post_bounded_when_data_none():
    from api import SwitcherAPIHandler

    handler = SwitcherAPIHandler.__new__(SwitcherAPIHandler)
    handler.headers = {"Content-Length": str(SwitcherAPIHandler.MAX_MGMT_BODY_BYTES + 1024)}

    class FailRead:
        def read(self, *args, **kwargs):
            raise AssertionError("unbounded read")

    handler.rfile = FailRead()
    errors = []
    handler.send_error_response = lambda code, msg, **kwargs: errors.append((code, msg))

    handler.handle_api_models_import_post(None)
    assert errors
    assert errors[0][0] == 413
