#!/usr/bin/env python3
"""Prefetch and SHA256-verify pinned local GGUF checkpoints configured in config/models.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_eval import CONFIG_PATH, ensure_local_gguf, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefetch pinned local GGUF checkpoints.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_cfg = cfg["benchmark"]
    local_models = [m for m in cfg["models"] if m["quota_tier"] == "local"]
    if args.models:
        wanted = set(args.models)
        local_models = [m for m in local_models if m["model_key"] in wanted]

    for m in local_models:
        print(f"=== Ensuring {m['model_key']} ({m['parameter_count_or_tier']}, {m['quantization_or_precision']}) ===")
        ensure_local_gguf(m, bench_cfg)
    print("All requested local GGUF checkpoints verified.")


if __name__ == "__main__":
    main()
