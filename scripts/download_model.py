#!/usr/bin/env python3
"""
Model downloader utility for LlamaShift.
Downloads GGUF models directly into ~/models with progress bar.
"""

import os
import sys
import argparse

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

PRESET_MODELS = {
    "qwen2.5-7b": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "subdir": "Qwen2.5-7B-Instruct-GGUF",
        "files": [
            ("qwen2.5-7b-instruct-q4_k_m.gguf", "qwen2.5-7b-instruct-q4_k_m.gguf"),
        ],
        "desc": "Qwen 2.5 7B Instruct (Q4_K_M, ~4.7 GB — great for 8 GB GPUs)",
    },
    "llama-3.1-8b": {
        "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "subdir": "Meta-Llama-3.1-8B-Instruct-GGUF",
        "files": [
            ("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
        ],
        "desc": "Meta Llama 3.1 8B Instruct (Q4_K_M, ~4.9 GB — great for 8 GB GPUs)",
    },
    "gemma-3-12b": {
        "repo_id": "bartowski/google_gemma-3-12b-it-GGUF",
        "subdir": "google_gemma-3-12b-it-GGUF",
        "files": [
            ("google_gemma-3-12b-it-Q4_K_M.gguf", "google_gemma-3-12b-it-Q4_K_M.gguf"),
        ],
        "desc": "Google Gemma 3 12B-it (Q4_K_M, ~7.3 GB — great for 12–16 GB GPUs)",
    },
    "qwen4-35b": {
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "subdir": "Qwen4-35B-A3B-GGUF",
        "files": [
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            ("mmproj-BF16.gguf", "mmproj-Qwen4-35B-A3B-BF16.gguf"),
        ],
        "desc": "Qwen 4 35B-A3B MoE (UD-Q4_K_XL, ~33.8 GB w/ Engram + Vision BF16)",
    },
    "muse-glimmer-1.5": {
        "repo_id": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "subdir": "Muse-Glimmer-1.5-30B-GGUF",
        "files": [
            ("Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf", "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"),
            ("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
            ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        ],
        "desc": "Meta Muse Glimmer 1.5 30B (UD-Q5_K_XL, ~20.3 GB + Vision Q8 + DFlash)",
    },
    "inkling-2-mini": {
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "subdir": "Inkling-2-Mini-GGUF",
        "files": [
            ("Inkling-2-Mini-UD-Q8_K_XL.gguf", "Inkling-2-Mini-UD-Q8_K_XL.gguf"),
            ("mmproj-BF16.gguf", "mmproj-Inkling-2-Mini-BF16.gguf"),
            ("dspark-Inkling-2-Mini-Q8_0.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"),
        ],
        "desc": "Thinking Machines Inkling 2 Mini (UD-Q8_K_XL, ~21.3 GB + Vision BF16 + DSpark)",
    },
    "gemma-4-31b": {
        "repo_id": "unsloth/gemma-4-31B-it-GGUF",
        "subdir": "gemma-4-31B-it-GGUF",
        "files": [
            ("gemma-4-31B-it-UD-Q5_K_XL.gguf", "gemma-4-31B-it-UD-Q5_K_XL.gguf"),
            ("mmproj-BF16.gguf", "mmproj-gemma-4-31B-it-BF16.gguf"),
            ("mtp-gemma-4-31B-it.gguf", "mtp-gemma-4-31B-it.gguf"),
        ],
        "desc": "Google Gemma 4 31B-it (UD-Q5_K_XL, ~20.4 GB + Vision BF16 + MTP)",
    },
    "qwen4-35b-cyber": {
        "repo_id": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        "subdir": "Qwen4-35B-A3B-Cyber-GGUF",
        "files": [
            ("Qwen4-35B-A3B-Cyber-Q4_K_M.gguf", "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"),
        ],
        "desc": "Qwen 4 35B-A3B Cyber Uncensored (Q4_K_M, ~30.6 GB; shares Qwen4 mmproj)",
    },
    "nemotron-bolt-e4b": {
        "repo_id": "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
        "subdir": "NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
        "files": [
            ("NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf", "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf"),
            ("mmproj-Q8_0.gguf", "mmproj-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"),
            ("dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf", "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"),
        ],
        "desc": "NVIDIA Nemotron 3.5 Bolt E4B (UD-Q5_K_XL, ~5.4 GB + Vision Q8 + DFlash)",
    },
}


def build_parser():
    parser = argparse.ArgumentParser(description="Download GGUF models for LlamaShift")
    parser.add_argument(
        "model",
        nargs="?",
        choices=list(PRESET_MODELS.keys()),
        default="qwen2.5-7b",
        help="Preset model to download (default: qwen2.5-7b). Ignored if --repo is provided.",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Hugging Face repository ID to download from (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF)",
    )
    parser.add_argument(
        "--file",
        dest="files",
        action="append",
        default=None,
        help="Filename inside --repo to download (can be passed multiple times)",
    )
    parser.add_argument(
        "--dest",
        default="~/models",
        help="Destination directory (default: ~/models)",
    )
    return parser


def resolve_download_spec(args):
    """Return (repo_id, subdir, files_list, desc) from parsed CLI args."""
    if args.repo:
        if not args.files:
            raise ValueError("--file is required when using --repo")
        subdir = args.repo.rstrip("/").split("/")[-1]
        files = [(f, os.path.basename(f)) for f in args.files]
        return args.repo, subdir, files, f"Custom HF repo {args.repo}"
    preset = PRESET_MODELS[args.model]
    return preset["repo_id"], preset["subdir"], preset["files"], preset["desc"]


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        repo_id, subdir, files, desc = resolve_download_spec(args)
    except ValueError as e:
        parser.error(str(e))
        return 2

    if hf_hub_download is None:
        print("[!] Missing dependency 'huggingface_hub'. Install with: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    dest_dir = os.path.expanduser(args.dest)
    repo_dir = os.path.join(dest_dir, subdir)
    os.makedirs(repo_dir, exist_ok=True)

    print(f"[*] Downloading {desc}...")
    print(f"    From: {repo_id}")
    print(f"    Into: {repo_dir}")

    for repo_path, link_name in files:
        link_path = os.path.join(dest_dir, link_name)
        target_path = os.path.join(repo_dir, repo_path)

        if not os.path.exists(target_path):
            print(f"    -> Fetching {repo_path}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_path,
                local_dir=repo_dir,
            )
        else:
            print(f"    [!] Already exists: {target_path}")

        rel_target = os.path.join(subdir, repo_path)
        if os.path.islink(link_path):
            if os.readlink(link_path) != rel_target:
                os.unlink(link_path)
                os.symlink(rel_target, link_path)
        elif not os.path.exists(link_path):
            os.symlink(rel_target, link_path)
        print(f"    [✓] Linked {link_name} -> {rel_target}")

    print(f"\n[✓] Model ready in {dest_dir}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
