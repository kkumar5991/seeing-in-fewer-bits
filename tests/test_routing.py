import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fewerbits.features import write_shard
from fewerbits.routing import (bootstrap_budget, expected_top_sum, normalized_area, routed_accuracy,
                               routed_precision_recall, routing_curve)

ROOT = Path(__file__).resolve().parents[1]


def test_expected_top_sum_ties_and_fractions():
    s = [3, 2, 2, 1]
    v = [10, 1, 3, 100]
    assert expected_top_sum(s, v, 1) == 10
    assert expected_top_sum(s, v, 2) == 10 + 2          # half of the tied pair's sum (1 + 3)
    assert expected_top_sum(s, v, 3) == 14
    assert expected_top_sum(s, v, 3.5) == 14 + 50
    assert expected_top_sum(s, v, 0) == 0 and expected_top_sum(s, v, 99) == 114
    # Constant scores = random routing: linear in k.
    assert expected_top_sum([0] * 4, v, 2) == pytest.approx(114 / 2)


def test_routed_accuracy_endpoints_oracle_and_random():
    rng = np.random.default_rng(0)
    s_low = rng.integers(0, 2, 200).astype(float)
    s_ref = rng.integers(0, 2, 200).astype(float)
    d = s_ref - s_low
    budgets = np.linspace(0, 1, 11)
    for scores in [rng.normal(size=200), d, np.zeros(200)]:
        c = routing_curve(scores, s_low, d, budgets)
        assert c[0] == pytest.approx(s_low.mean()) and c[-1] == pytest.approx(s_ref.mean())
    rand = routing_curve(np.zeros(200), s_low, d, budgets)
    assert np.allclose(rand, s_low.mean() + budgets * d.mean())
    oracle = routing_curve(d, s_low, d, budgets)
    assert np.all(oracle >= rand - 1e-12)
    # The oracle's best accuracy: every degraded question fixed, nothing else routed.
    assert oracle.max() == pytest.approx(s_low.mean() + (d > 0).sum() / 200)
    assert normalized_area(oracle, rand, oracle) == 1 and normalized_area(rand, rand, oracle) == 0
    assert routed_accuracy(d, s_low, d, (d > 0).mean()) == pytest.approx(oracle.max())


def test_bootstrap_gains_are_relative_to_each_resample():
    # The oracle never routes a question that 16bit gets wrong, so its gain is >= 0 in every
    # resample; random's mean gain is budget * mean delta.
    rng = np.random.default_rng(1)
    s_low = rng.integers(0, 2, 300).astype(float)
    d = np.where(rng.uniform(size=300) < 0.05, 1.0 - s_low, 0.0) - np.where(rng.uniform(size=300) < 0.03, s_low, 0.0)
    boot = bootstrap_budget({"oracle": d, "random": np.zeros(300)}, s_low, d, np.arange(300) // 2,
                            [0.1, 0.5], n_boot=300)
    assert boot["oracle"].min() >= 0
    assert boot["random"][:, 1].mean() == pytest.approx(0.5 * d.mean(), abs=0.01)


def test_precision_recall():
    labels = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    perfect = labels + 0.0
    assert routed_precision_recall(perfect, labels, 0.2) == (1.0, 1.0)
    p, r = routed_precision_recall(np.zeros(10), labels, 0.5)
    assert p == pytest.approx(0.2) and r == pytest.approx(0.5)


def _synthetic_run(tmp_path, n=900, hidden=24, seed=0):
    """Outputs + manifest where nf4 breaks on low-margin questions and along one hidden direction."""
    rng = np.random.default_rng(seed)
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    caps = {"gqa": ["attribute", "spatial_relational"], "textvqa": ["text_reading"]}
    manifest, rows = [], {"16bit": [], "nf4": []}
    feats = rng.normal(size=(n, hidden)).astype(np.float32)
    margin = rng.uniform(0, 1, n)
    risk = 3 * (0.3 - margin) + 1.5 * feats[:, 0]
    sensitive = rng.uniform(size=n) < 1 / (1 + np.exp(-(risk - 2.0)))
    for i in range(n):
        ds = "gqa" if i % 2 else "textvqa"
        cap = caps[ds][i % len(caps[ds])]
        uid = f"{ds}:{i}"
        manifest.append({"uid": uid, "dataset": ds, "image_id": str(i // 2), "question": f"what is {i}?",
                         "answers": ["yes"] * (1 if ds == "gqa" else 10), "capability": cap,
                         "fold": ["train", "train", "train", "val", "test"][(i // 2) % 5]})
        ref_ok = rng.uniform() < 0.8 or sensitive[i]
        low_ok = ref_ok and not sensitive[i]
        for prec, ok in [("16bit", ref_ok), ("nf4", low_ok)]:
            rows[prec].append({"uid": uid, "dataset": ds, "capability": cap,
                               "raw_prediction": "yes" if ok else "no", "latency_s": 0.2,
                               "n_input_tokens": 300 + i % 50, "n_output_tokens": 2,
                               "logprob_mean": -1 + margin[i], "logprob_min": -1 + margin[i],
                               "logprob_sum": -1 + margin[i], "first_token_logprob": -1 + margin[i],
                               "first_token_margin": margin[i], "first_token_entropy": 1 - margin[i]})
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
    out.mkdir()
    for prec, rs in rows.items():
        (out / f"{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        write_shard(out / "features" / prec, [r["uid"] for r in rs], list(feats))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"model: {{id: test/Toy-VL-Instruct}}\npaths: {{data_dir: {data}, outputs_dir: {out}}}\n")
    return cfg


def test_train_router_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    cfg = _synthetic_run(tmp_path)
    res = tmp_path / "rq2"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/train_router.py"), "--config", str(cfg),
                           "--out", str(res), "--n-boot", "100"], capture_output=True, text=True,
                          cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""})
    assert proc.returncode == 0, proc.stderr[-2000:]
    for name in ["rq2.md", "ablation.csv", "budgets.csv", "comparisons.csv", "deployed.csv",
                 "curve.csv", "test_predictions.csv", "routing_curve.png"]:
        assert (res / name).exists(), name
    b = pd.read_csv(res / "budgets.csv").set_index(["policy", "budget_pct"]).accuracy
    for budget in [10.0, 20.0, 30.0]:
        assert b["learned", budget] > b["random", budget]
        assert b["oracle", budget] >= b["learned", budget]
    abl = pd.read_csv(res / "ablation.csv")
    # The planted signal is in confidence and hidden state, not in metadata.
    best_meta = abl[abl.features == "meta"].test_pr_auc.max()
    best_conf = abl[abl.features == "conf"].test_pr_auc.max()
    assert best_conf > best_meta
