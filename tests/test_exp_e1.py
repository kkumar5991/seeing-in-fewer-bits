import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_e1  # noqa: E402


def test_cascade_latency_formula():
    nf4_lat = np.array([0.2, 0.2, 0.2, 0.2])
    b16_lat = np.array([1.0, 0.1, 0.1, 0.1])
    scores = np.array([0.9, 0.5, 0.2, 0.1])
    # Top 25% (1 item) routes index 0 with lat_16bit=1.0 -> 0.2 + 1.0/4 = 0.45
    assert analyze_e1.cascade_latency_s(nf4_lat, b16_lat, scores, 0.25) == pytest.approx(0.45)
    assert analyze_e1.cascade_latency_s(nf4_lat, b16_lat, scores, 0.0) == pytest.approx(0.2)
    assert analyze_e1.cascade_latency_s(nf4_lat, b16_lat, scores, 1.0) == pytest.approx(
        0.2 + b16_lat.mean()
    )


def test_runs_and_cascade_tables(tmp_path):
    ref_dir = tmp_path / "ref"
    router_dir = tmp_path / "router"
    out_dir = tmp_path / "exp_e1"
    ref_dir.mkdir()
    router_dir.mkdir()
    out_dir.mkdir()

    uids = ["gqa:1", "gqa:2", "gqa:3", "gqa:4"]
    for prec, ans in [("nf4", ["yes", "no", "red", "2"]), ("16bit", ["yes", "yes", "red", "two"])]:
        rows = [
            {"uid": u, "dataset": "gqa", "capability": "attribute", "raw_prediction": a,
             "latency_s": 0.2, "score": 1.0}
            for u, a in zip(uids, ans)
        ]
        (ref_dir / f"{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    for setup, lat_nf4, lat_16 in [("a", 0.3, 0.5), ("b", 0.3, 2.0), ("c", 0.3, 0.5)]:
        for prec, lat, ans in [
            ("nf4", lat_nf4, ["yes", "no", "red", "2"]),
            ("16bit", lat_16, ["yes", "yes", "red", "2"]),
        ]:
            rows = [
                {"uid": u, "dataset": "gqa", "capability": "attribute", "raw_prediction": a,
                 "latency_s": lat, "score": 0.75 if prec == "nf4" else 1.0}
                for u, a in zip(uids, ans)
            ]
            (out_dir / f"{setup}_{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (out_dir / f"{setup}_{prec}.meta.json").write_text(json.dumps({
                "environment": {"gpu": "NVIDIA L4"},
                "model": {"load_time_s": 5.0, "load_peak_mem_bytes": 8 * 1024**3,
                          "footprint_bytes": 6 * 1024**3},
                "inference_peak_mem_bytes": 9 * 1024**3,
            }))

    runs_df, loaded = analyze_e1.compute_runs_table(out_dir, ref_dir)
    b16_a = runs_df[(runs_df.setup == "a") & (runs_df.precision == "16bit")].iloc[0]
    assert b16_a["identical_raw_pct_a100"] == pytest.approx(75.0)
    assert b16_a["identical_norm_pct_a100"] == pytest.approx(100.0)

    preds_df = pd.DataFrame({
        "uid": uids,
        "score_learned": [0.9, 0.8, 0.2, 0.1],
        "score_nf4_confidence": [-0.1, -0.2, -0.8, -0.9],
        "score_low": [1.0, 0.0, 1.0, 1.0],
        "score_ref": [1.0, 1.0, 1.0, 1.0],
    })
    curve_df = pd.DataFrame({
        "budget": [0.0, 0.1, 0.2, 0.3, 1.0],
        "learned": [0.75, 0.80, 0.85, 0.90, 1.0],
        "nf4 confidence": [0.75, 0.78, 0.82, 0.86, 1.0],
    })
    cascade_df = analyze_e1.compute_cascade_table(loaded, preds_df, curve_df, [0.1, 0.2, 0.3])
    assert len(cascade_df) == 3 * (2 + 2 * 3)


def test_analyze_e1_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("tabulate")
    ref_dir = tmp_path / "ref"
    router_dir = tmp_path / "router"
    out_dir = tmp_path / "exp_e1"
    ref_dir.mkdir()
    router_dir.mkdir()
    out_dir.mkdir()

    uids = ["gqa:1", "gqa:2", "gqa:3", "gqa:4"]
    for prec, ans in [("nf4", ["yes", "no", "red", "2"]), ("16bit", ["yes", "yes", "red", "two"])]:
        rows = [
            {"uid": u, "dataset": "gqa", "capability": "attribute", "raw_prediction": a,
             "latency_s": 0.2, "score": 1.0}
            for u, a in zip(uids, ans)
        ]
        (ref_dir / f"{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    for setup, lat_nf4, lat_16 in [("a", 0.3, 0.5), ("b", 0.3, 2.0), ("c", 0.3, 0.5)]:
        for prec, lat, ans in [
            ("nf4", lat_nf4, ["yes", "no", "red", "2"]),
            ("16bit", lat_16, ["yes", "yes", "red", "2"]),  # "2" == "two" after normalization
        ]:
            rows = [
                {"uid": u, "dataset": "gqa", "capability": "attribute", "raw_prediction": a,
                 "latency_s": lat, "score": 0.75 if prec == "nf4" else 1.0}
                for u, a in zip(uids, ans)
            ]
            (out_dir / f"{setup}_{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (out_dir / f"{setup}_{prec}.meta.json").write_text(json.dumps({
                "environment": {"gpu": "NVIDIA L4"},
                "model": {"load_time_s": 5.0, "load_peak_mem_bytes": 8 * 1024**3,
                          "footprint_bytes": 6 * 1024**3},
                "inference_peak_mem_bytes": 9 * 1024**3,
            }))

    pd.DataFrame({
        "uid": uids,
        "score_learned": [0.9, 0.8, 0.2, 0.1],
        "score_nf4_confidence": [-0.1, -0.2, -0.8, -0.9],
        "score_low": [1.0, 0.0, 1.0, 1.0],
        "score_ref": [1.0, 1.0, 1.0, 1.0],
    }).to_csv(router_dir / "test_predictions.csv", index=False)

    pd.DataFrame({
        "budget": [0.0, 0.1, 0.2, 0.3, 1.0],
        "learned": [0.75, 0.80, 0.85, 0.90, 1.0],
        "nf4 confidence": [0.75, 0.78, 0.82, 0.86, 1.0],
    }).to_csv(router_dir / "curve.csv", index=False)

    cfg = tmp_path / "e1.yaml"
    cfg.write_text(
        f"model: {{id: Qwen/Qwen3-VL-8B-Instruct}}\n"
        f"paths: {{outputs_dir: {out_dir}}}\n"
        f"e1:\n"
        f"  reference_dir: {ref_dir}\n"
        f"  router_dir: {router_dir}\n"
        f"  budgets: [0.1, 0.2, 0.3]\n"
    )

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/exp/analyze_e1.py"), "--config", str(cfg)],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in ["e1.md", "e1_runs.csv", "e1_cascade.csv", "e1_accuracy_vs_latency.png"]:
        assert (out_dir / fname).exists(), fname

    runs = pd.read_csv(out_dir / "e1_runs.csv")
    b16_a = runs[(runs.setup == "a") & (runs.precision == "16bit")].iloc[0]
    assert b16_a["identical_raw_pct_a100"] == pytest.approx(75.0)
    assert b16_a["identical_norm_pct_a100"] == pytest.approx(100.0)
