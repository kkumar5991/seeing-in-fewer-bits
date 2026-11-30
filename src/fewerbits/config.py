"""YAML configs with single inheritance.

A config may name another config in a `base:` key (path relative to itself). Its values
override the base's, merged key by key, so a per-model config only lists what differs:

    base: pilot.yaml
    model:
      id: Qwen/Qwen3-VL-8B-Instruct

Shell scripts read single values with:  python -m fewerbits.config CONFIG paths.outputs_dir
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
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    return _merge(load_config(path.parent / base, _seen + (path,)), cfg)


def get(cfg: dict, dotted: str):
    value = cfg
    for key in dotted.split("."):
        value = value[key]
    return value


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m fewerbits.config CONFIG KEY.PATH")
    print(get(load_config(sys.argv[1]), sys.argv[2]))
