"""YAML configs with inheritance (`base:`).

A config may name one or more configs in a `base:` key (paths relative to itself). They are
merged in order, then the config's own values on top, key by key (lists are replaced, not merged):

    base: [common.yaml, models/qwen3vl8b.yaml]
    paths:
      outputs_dir: outputs/main_qwen3vl8b

Shell scripts read single values with:  python -m fewerbits.config CONFIG paths.outputs_dir [DEFAULT]
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path, _seen: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"config inheritance cycle: {' -> '.join(map(str, _seen + (path,)))}")
    cfg = yaml.safe_load(path.read_text()) or {}
    bases = cfg.pop("base", None) or []
    merged: dict = {}
    for base in [bases] if isinstance(bases, str) else bases:
        merged = _merge(merged, load_config(path.parent / base, _seen + (path,)))
    return _merge(merged, cfg)


def get(cfg: dict, dotted: str):
    value = cfg
    for key in dotted.split("."):
        value = value[key]
    return value


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python -m fewerbits.config CONFIG KEY.PATH [DEFAULT]")
    try:
        print(get(load_config(sys.argv[1]), sys.argv[2]))
    except KeyError:
        if len(sys.argv) == 3:
            raise
        print(sys.argv[3])
