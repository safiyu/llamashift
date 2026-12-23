"""Unit tests for llama-server auto-detection, first-boot prefill, and model templates API."""
import io
import json
import os
import stat

import api
import config
import launcher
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


def _make_fake_binary(path):
    path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_detect_llama_server_env_and_path(tmp_path, monkeypatch):
    fake_bin = _make_fake_binary(tmp_path / "llama-server")
    monkeypatch.setenv("LLAMA_SERVER_BIN", fake_bin)
    assert config.detect_llama_server_binary() == fake_bin
    assert fake_bin in config.detect_llama_server_candidates()

    monkeypatch.delenv("LLAMA_SERVER_BIN", raising=False)
    monkeypatch.delenv("LLAMASHIFT_BINARY_PATH", raising=False)
    monkeypatch.setattr(config.shutil, "which", lambda name: fake_bin if "llama-server" in name else None)
    assert config.detect_llama_server_binary() == fake_bin


def test_load_config_prefills_on_first_boot_and_placeholder_without_overwriting_custom(tmp_path, monkeypatch):
    fake_bin = _make_fake_binary(tmp_path / "llama-server")
    monkeypatch.setattr(config, "detect_llama_server_binary", lambda: fake_bin)

    cfg_file = tmp_path / "config.json"
    tpl_file = tmp_path / "config.json.template"
    tpl_file.write_text(json.dumps({"binaryPath": "/path/to/llama-server", "models": {}}), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(config, "CONFIG_TEMPLATE", str(tpl_file))

    # First boot: seeds config.json from template and prefills binaryPath
    loaded = config.load_config()
    assert loaded["binaryPath"] == fake_bin
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["binaryPath"] == fake_bin

    # Existing config with placeholder gets prefilled
    cfg_file.write_text(json.dumps({"binaryPath": "", "models": {}}), encoding="utf-8")
    loaded2 = config.load_config()
    assert loaded2["binaryPath"] == fake_bin
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["binaryPath"] == fake_bin

    # Explicit user binaryPath is NEVER overwritten
    custom_path = "/opt/custom/my-llama-server"
    cfg_file.write_text(json.dumps({"binaryPath": custom_path, "models": {}}), encoding="utf-8")
    loaded3 = config.load_config()
    assert loaded3["binaryPath"] == custom_path
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["binaryPath"] == custom_path


def test_launcher_prepare_data_dir_prefills_binary(tmp_path, monkeypatch):
    fake_bin = _make_fake_binary(tmp_path / "llama-server")
    monkeypatch.setattr(config, "detect_llama_server_binary", lambda: fake_bin)

    home = tmp_path / "ls-home"
    launcher.prepare_data_dir(str(home))
    seeded = json.loads((home / "config.json").read_text(encoding="utf-8"))
    assert seeded["binaryPath"] == fake_bin

    # Existing file is never overwritten
    (home / "config.json").write_text(json.dumps({"binaryPath": "/custom/bin", "models": {}}), encoding="utf-8")
    launcher.prepare_data_dir(str(home))
    after = json.loads((home / "config.json").read_text(encoding="utf-8"))
    assert after["binaryPath"] == "/custom/bin"


def test_model_templates_catalog_valid():
    templates = config.MODEL_TEMPLATES
    assert len(templates) >= 10
    seen_ids = set()
    valid_categories = {"general", "coding", "reasoning", "vision", "small", "embeddings"}
    for tpl in templates:
        assert tpl["id"] and tpl["id"] not in seen_ids
        seen_ids.add(tpl["id"])
        assert tpl["name"]
        assert tpl["category"] in valid_categories
        assert tpl["vramHint"]
        assert tpl["summary"]
        cfg = tpl["config"]
        assert cfg["filename"].endswith(".gguf")
        assert isinstance(cfg["ctxSize"], int) and cfg["ctxSize"] >= 512
        assert isinstance(cfg["nParallel"], int) and cfg["nParallel"] >= 1
        assert isinstance(cfg["nGpuLayers"], int) and cfg["nGpuLayers"] >= 0


def test_api_templates_and_config_detected_binary(tmp_path, monkeypatch):
    fake_bin = _make_fake_binary(tmp_path / "llama-server")
    monkeypatch.setattr(config, "detect_llama_server_candidates", lambda: [fake_bin])
    monkeypatch.setattr(config, "detect_llama_server_binary", lambda: fake_bin)

    h_tpl = _MockHandler(path="/api/templates")
    h_tpl.handle_api_templates()
    assert h_tpl.sent[0][0] == 200
    assert len(h_tpl.sent[0][1]["templates"]) == len(config.MODEL_TEMPLATES)

    h_cfg = _MockHandler(path="/api/config")
    h_cfg.handle_api_config_get()
    assert h_cfg.sent[0][0] == 200
    payload = h_cfg.sent[0][1]
    assert payload["detectedBinary"] == fake_bin
    assert payload["detectedBinaries"] == [fake_bin]
