from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None, overrides=()):
    """Load a YAML config. overrides are "dotted.key=value" strings, e.g. "congestion.p_start=0.02"."""
    path = Path(path) if path else ROOT / "config" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for k in parents:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"unknown config key {key!r}")
        node[leaf] = yaml.safe_load(value)
    return cfg
