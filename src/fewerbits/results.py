"""Load scored run outputs and compare precisions: shared by summarize.py and analyze_rq1.py.

No torch dependency, so the analysis runs on a laptop from downloaded outputs.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.data import assign_capability, read_manifest
from fewerbits.scoring import clean_prediction, normalize_answer, score

REFERENCE = "16bit"
GiB = 1024**3


def load_scored(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """All precisions of one config as one long frame (one row per question x precision), plus metas.

    Scores are recomputed from raw predictions and the manifest's answers, so scoring fixes apply
    without re-running inference. `image_id`, `fold` and `question` come from the manifest too, and
    capabilities are relabelled with the current `assign_capability` rules.
    Without a manifest (e.g. outputs downloaded without data/), the scores stored at inference time
    are used and every question is its own bootstrap cluster.
    """
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    manifest_path = data_dir / "manifest.jsonl"
    manifest = {r["uid"]: r for r in read_manifest(manifest_path)} if manifest_path.exists() else None
    if manifest is None:
        warnings.warn(f"{manifest_path} not found: using stored scores, no image clustering", stacklevel=2)

    frames, metas = [], {}
    for path in sorted(out_dir.glob("*.jsonl")):
        precision = path.stem
        df = pd.read_json(path, lines=True, dtype={"raw_prediction": str})
        if df.empty:
            continue
        df = df.drop_duplicates("uid", keep="last")
        df["precision"] = precision
        df["raw_prediction"] = df.raw_prediction.fillna("")
        if manifest is not None:
            df["score"] = [score(d, p, manifest[u]["answers"])
                           for d, p, u in zip(df.dataset, df.raw_prediction, df.uid)]
            df["image_id"] = [manifest[u]["image_id"] for u in df.uid]
            df["fold"] = [manifest[u].get("fold") for u in df.uid]
            df["question"] = [manifest[u].get("question", "") for u in df.uid]
            # Current labelling rules, not the label stored at build time (see assign_capability).
            df["capability"] = [assign_capability(d, manifest[u].get("meta", {}),
                                                  manifest[u].get("question", ""))
                                for d, u in zip(df.dataset, df.uid)]
        else:
            df["image_id"] = df.uid
            df["fold"] = None
            df["question"] = ""
        df["answer"] = [normalize_answer(clean_prediction(p)) for p in df.raw_prediction]
        frames.append(df)
        meta_path = out_dir / f"{precision}.meta.json"
        if meta_path.exists():
            metas[precision] = json.loads(meta_path.read_text())
    if not frames:
        raise SystemExit(f"no outputs in {out_dir}")
    return pd.concat(frames, ignore_index=True), metas


def paired(df: pd.DataFrame, low: str, reference: str = REFERENCE) -> pd.DataFrame:
    """One row per question answered at both precisions: score/answer at each, plus delta.

    delta = s_reference - s_low, so positive means quantization hurt.
    """
    cols = ["uid", "dataset", "capability", "image_id", "score", "answer", "first_token_margin"]
    ref = df[df.precision == reference][cols]
    lo = df[df.precision == low][["uid", "score", "answer"]]
    m = ref.merge(lo, on="uid", suffixes=("_ref", "_low"))
    m["delta"] = m.score_ref - m.score_low
    m["answer_changed"] = m.answer_ref != m.answer_low
    return m


def cluster_bootstrap(values, clusters, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the mean, resampling whole clusters (images) with replacement.

    Questions on the same image are correlated, so resampling them independently would make the
    interval too narrow. With one question per cluster this is the ordinary bootstrap.
    """
    values = np.asarray(values, dtype=float)
    codes, _ = pd.factorize(pd.Series(clusters))
    sums = np.bincount(codes, weights=values)
    counts = np.bincount(codes).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def mean_ci(values, clusters, n_boot: int = 5000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean with a percentile CI and a two-sided bootstrap p-value for mean == 0."""
    values = np.asarray(values, dtype=float)
    boot = cluster_bootstrap(values, clusters, n_boot, seed)
    a = (1 - level) / 2
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    if np.all(values == 0):
        p = 1.0
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(boot, a)),
            "ci_high": float(np.quantile(boot, 1 - a)), "p_boot": float(min(1.0, p))}


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control, no independence assumption)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


TRANSITIONS = ["same_answer", "changed_same_score", "changed_worse", "changed_better"]


def transition(row) -> str:
    """Classify one paired question by what quantization did to its answer and score."""
    if not row.answer_changed:
        return "same_answer"
    if row.delta > 0:
        return "changed_worse"
    if row.delta < 0:
        return "changed_better"
    return "changed_same_score"


def resources(df: pd.DataFrame, metas: dict) -> pd.DataFrame:
    """Per precision: accuracy, latency, footprint, peak memory, load time."""
    res = df.groupby("precision").agg(
        accuracy=("score", "mean"),
        latency_mean_s=("latency_s", "mean"),
        latency_p50_s=("latency_s", "median"),
        latency_p95_s=("latency_s", lambda s: s.quantile(0.95)),
        input_tokens_mean=("n_input_tokens", "mean"),
    )
    for p, m in metas.items():
        if p not in res.index:
            continue
        res.loc[p, "footprint_GiB"] = m["model"]["footprint_bytes"] / GiB
        if m.get("inference_peak_mem_bytes"):
            res.loc[p, "peak_mem_GiB"] = m["inference_peak_mem_bytes"] / GiB
        res.loc[p, "load_time_s"] = m["model"]["load_time_s"]
        res.loc[p, "gpu"] = m["environment"].get("gpu")
    return res
