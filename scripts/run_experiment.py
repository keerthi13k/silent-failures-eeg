#!/usr/bin/env python3
"""
Experiment entrypoint. Right now (Week 1) this loads and merges the
config files and prints the resolved configuration as a smoke test
that the config-driven pipeline works end to end — no experiment
should ever be run from hardcoded values once Weeks 4-8 wire in the
actual training/evaluation logic.

Usage:
    python scripts/run_experiment.py --config configs/base.yaml \
        --data-config configs/data.yaml --model-config configs/models.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    args = parser.parse_args()

    for path in (args.config, args.data_config, args.model_config):
        if not Path(path).exists():
            print(f"Config not found: {path}", file=sys.stderr)
            return 1

    resolved = load_yaml(args.config)
    resolved = deep_merge(resolved, {"data": load_yaml(args.data_config)})
    resolved = deep_merge(resolved, {"models": load_yaml(args.model_config)})

    print(yaml.safe_dump(resolved, sort_keys=False))
    print(
        "\n[Week 1 smoke test only] Config resolved successfully. "
        "Training/evaluation logic wires in starting Week 4 — see docs/design_log.md.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
