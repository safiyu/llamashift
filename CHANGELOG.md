# Changelog

All notable changes to LlamaShift are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-24

First public release: a GPU-aware web dashboard, dynamic model switcher, and
unified OpenAI-compatible gateway for `llama.cpp`.

### Added

- **Unified OpenAI gateway** (`/v1/*`) on a fixed port: routes requests by model
  ID, cold-starts stopped models, streams SSE responses, and gracefully drains
  active requests before swapping models.
- **Web dashboard** with live CPU/RAM/GPU gauge tiles, Model Switchboard, live
  logs drawer (filter, wrap, auto-scroll, copy), Cyber-Deck and Obsidian Studio
  themes, and a dual-panel full-screen layout.
- **WebSocket telemetry streaming** with automatic HTTP polling fallback.
- **Multi-GPU and Apple Silicon support**: NVIDIA CUDA (`nvidia-smi`), AMD ROCm
  (`amd-smi`, `rocm-smi`, `rocminfo`), and Metal telemetry (`sysctl`, `vm_stat`,
  `system_profiler`).
- **Benchmark runner** for speed and VRAM measurement, chat playground,
  JSON config editor with model templates, GGUF VRAM estimator, and a
  Hugging Face model downloader.
- **MCP server** for AI-agent workflows.
- **llama.cpp auto-detection** and startup setup checks; single-port,
  multi-port, and dedicated-GPU serving modes.
- **pip-installable package** (`llamashift` console script) with a version API.

### Fixed

- Hardened gateway, entrypoints, port handling, and model-swap sequencing.
- Security and audit fixes across the management API and static server.
- Model card overflow in the dashboard; resizable logs drawer.

### Chore / Docs

- Apache-2.0 license, contributing guidelines, and Contributor Covenant code
  of conduct.
- Packaged for pip/setuptools with flat-module compatibility; single-source
  version in `version.py` enforced by tests.
- Repository hygiene: local config, backups, and AI tooling caches kept out of
  version control.

[1.0.0]: https://github.com/safiyu/llamashift/releases/tag/v1.0.0