"""Shard-based store for per-question hidden-state features.

Layout: <outputs_dir>/features/<precision>/shard_00000.npz, each with arrays
`uids` (str) and `feats` (float32, n x hidden_size). run_inference.py writes a
shard just before appending the matching JSONL rows, so after a preemption every
JSONL row has a feature vector; a shard may hold extra uids from rows that were
never appended. Those questions are re-run on resume and the later vector wins.

No torch dependency, so teammates can load features on a laptop.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def feature_dir(outputs_dir: Path, precision: str) -> Path:
    return Path(outputs_dir) / "features" / precision


def write_shard(feat_dir: Path, uids: list[str], feats: list[np.ndarray]) -> Path:
    feat_dir.mkdir(parents=True, exist_ok=True)
    path = feat_dir / f"shard_{len(list(feat_dir.glob('shard_*.npz'))):05d}.npz"
    tmp = feat_dir / ".tmp_shard.npz"
    np.savez(tmp, uids=np.array(uids), feats=np.stack(feats).astype(np.float32))
    os.replace(tmp, path)  # atomic, so a killed job never leaves a half-written shard
    return path


def load_features(outputs_dir: Path, precision: str, uids: list[str] | None = None
                  ) -> tuple[list[str], np.ndarray]:
    """Return (uids, feats). Later shards override earlier ones for repeated uids.

    If `uids` is given, rows come back in that order and a missing uid raises KeyError.
    """
    by_uid: dict[str, np.ndarray] = {}
    for shard in sorted(feature_dir(outputs_dir, precision).glob("shard_*.npz")):
        with np.load(shard) as z:
            by_uid.update(zip(z["uids"].tolist(), z["feats"]))
    order = list(by_uid) if uids is None else list(uids)
    missing = [u for u in order if u not in by_uid]
    if missing:
        raise KeyError(f"{len(missing)} uids have no features for {precision}, e.g. {missing[:3]}")
    return order, np.stack([by_uid[u] for u in order]) if order else np.empty((0, 0), np.float32)
