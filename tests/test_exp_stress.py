import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_stress  # noqa: E402
from analyze_stress import score_chartqa, score_hallusion  # noqa: E402


def test_chartqa_relaxed_scoring():
    assert score_chartqa("42", ["42"]) == 1.0
    assert score_chartqa("41.5", ["42"]) == 1.0          # within 5%
    assert score_chartqa("35", ["42"]) == 0.0            # >5% error
    assert score_chartqa("50%", ["0.5"]) == 1.0
    assert score_chartqa("50%", ["50"]) == 1.0
    assert score_chartqa("United States.", ["united states"]) == 1.0


def test_hallusion_scoring():
    assert score_hallusion("Yes.", ["yes"]) == 1.0
    assert score_hallusion("No, it is blue.", ["no"]) == 1.0
    assert score_hallusion("Yes", ["no"]) == 0.0


def test_analyze_stress_tables(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "out"
    data.mkdir()
    out.mkdir()

    manifest = [
        {"uid": "chartqa:1", "dataset": "chartqa", "image_id": "c1", "capability": "human",
         "question": "val?", "answers": ["100"]},
        {"uid": "chartqa:2", "dataset": "chartqa", "image_id": "c2", "capability": "human",
         "question": "val?", "answers": ["50"]},
        {"uid": "hallusion:1", "dataset": "hallusion", "image_id": "h1", "capability": "VD",
         "question": "same?", "answers": ["yes"]},
        {"uid": "hallusion:2", "dataset": "hallusion", "image_id": "h2", "capability": "VD",
         "question": "same?", "answers": ["no"]},
    ]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))

    preds = {
        "16bit": ["100", "50", "yes", "no"],
        "nf4": ["100", "10", "no", "no"],
    }
    for prec, ans in preds.items():
        rows = [
            {"uid": m["uid"], "dataset": m["dataset"], "capability": m["capability"],
             "raw_prediction": a, "latency_s": 0.2, "first_token_margin": 0.9}
            for m, a in zip(manifest, ans)
        ]
        (out / f"{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    df = analyze_stress.compute_stress_deltas(out, data, n_boot=100)
    all_row = df[df["dataset"] == "all"].iloc[0]
    assert all_row["acc_16bit_pct"] == pytest.approx(100.0)
    assert all_row["acc_nf4_pct"] == pytest.approx(50.0)
    assert all_row["delta_pts"] == pytest.approx(50.0)
