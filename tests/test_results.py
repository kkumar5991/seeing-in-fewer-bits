import json
import warnings

import numpy as np
import pandas as pd
import pytest

from fewerbits.results import cluster_bootstrap, holm, load_scored, mean_ci, paired, transition


def test_bootstrap_constant_and_coverage():
    boot = cluster_bootstrap([0.5] * 10, list("aabbccddee"), n_boot=200)
    assert np.allclose(boot, 0.5)
    rng = np.random.default_rng(1)
    vals = rng.normal(2.0, 1.0, size=400)
    ci = mean_ci(vals, np.arange(400), n_boot=2000)
    assert ci["ci_low"] < vals.mean() < ci["ci_high"] and ci["ci_low"] > 1.7 and ci["p_boot"] < 0.01
    assert mean_ci(np.zeros(20), np.arange(20))["p_boot"] == 1.0


def test_bootstrap_clusters_widen_interval():
    # Every image has 4 identical questions: clustering by image must give a wider CI than
    # treating the 400 questions as independent.
    rng = np.random.default_rng(0)
    per_image = rng.choice([0.0, 1.0], size=100)
    vals = np.repeat(per_image, 4)
    images = np.repeat(np.arange(100), 4)
    iid = mean_ci(vals, np.arange(400), n_boot=2000)
    clustered = mean_ci(vals, images, n_boot=2000)
    assert (clustered["ci_high"] - clustered["ci_low"]) > 1.7 * (iid["ci_high"] - iid["ci_low"])


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_transition():
    row = lambda changed, delta: pd.Series({"answer_changed": changed, "delta": delta})  # noqa: E731
    assert transition(row(False, 0.0)) == "same_answer"
    assert transition(row(True, 0.0)) == "changed_same_score"
    assert transition(row(True, 1.0)) == "changed_worse"
    assert transition(row(True, -0.3)) == "changed_better"


def _write_run(out_dir, precision, preds):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{precision}.jsonl").open("w") as f:
        for uid, pred in preds.items():
            f.write(json.dumps({"uid": uid, "dataset": "gqa", "capability": "attribute",
                                "raw_prediction": pred, "latency_s": 0.1, "n_input_tokens": 10,
                                "first_token_margin": 0.9, "score": -1.0}) + "\n")


def test_load_scored_and_paired(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    manifest = [{"uid": "gqa:1", "image_id": "i1", "answers": ["red"], "fold": "train"},
                {"uid": "gqa:2", "image_id": "i1", "answers": ["2"], "fold": "train"},
                {"uid": "gqa:3", "image_id": "i2", "answers": ["cat"], "fold": "test"}]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
    _write_run(out, "16bit", {"gqa:1": "Red.", "gqa:2": "two", "gqa:3": "dog"})
    _write_run(out, "nf4", {"gqa:1": "blue", "gqa:2": "2", "gqa:3": "dog"})
    cfg = {"paths": {"data_dir": str(data), "outputs_dir": str(out)}}

    df, metas = load_scored(cfg)
    assert metas == {}
    # Scores are recomputed from the manifest (stored score -1 ignored); "Red." and "two" normalize.
    s = df.set_index(["precision", "uid"]).score
    assert s["16bit", "gqa:1"] == 1.0 and s["16bit", "gqa:2"] == 1.0 and s["16bit", "gqa:3"] == 0.0
    assert s["nf4", "gqa:1"] == 0.0

    p = paired(df, "nf4").set_index("uid")
    assert p.delta.to_dict() == {"gqa:1": 1.0, "gqa:2": 0.0, "gqa:3": 0.0}
    # "two" vs "2" is the same answer after normalization.
    assert p.answer_changed.to_dict() == {"gqa:1": True, "gqa:2": False, "gqa:3": False}
    assert p.image_id["gqa:2"] == "i1"


def test_load_scored_without_manifest_uses_stored_scores(tmp_path):
    out = tmp_path / "out"
    _write_run(out, "16bit", {"gqa:1": "1"})
    cfg = {"paths": {"data_dir": str(tmp_path / "missing"), "outputs_dir": str(out)}}
    with pytest.warns(UserWarning, match="not found"):
        df, _ = load_scored(cfg)
    assert df.score.tolist() == [-1.0] and df.image_id.tolist() == ["gqa:1"]
    # A numeric-looking prediction stays a string.
    assert df.raw_prediction.tolist() == ["1"] and df.answer.tolist() == ["1"]
    warnings.resetwarnings()
