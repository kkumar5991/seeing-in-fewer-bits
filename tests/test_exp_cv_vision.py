import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_cv_vision  # noqa: E402
from analyze_cv_vision import extract_choice_letter, score_mcq  # noqa: E402


def test_mcq_scoring():
    assert extract_choice_letter("(B)") == "B"
    assert extract_choice_letter("B. On the left") == "B"
    assert score_mcq("B", ["(B)"], ["right", "left"]) == 1.0
    assert score_mcq("left", ["(B)"], ["right", "left"]) == 1.0
    assert score_mcq("(A)", ["(B)"], ["right", "left"]) == 0.0


def test_analyze_cv_vision_tables(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "out"
    data.mkdir()
    out.mkdir()

    manifest = [
        {"uid": "cvbench:1", "dataset": "cv_bench", "image_id": "i1", "capability": "2D:count",
         "question": "q?", "choices": ["1", "2"], "answers": ["(A)"]},
        {"uid": "mmvp:1", "dataset": "mmvp", "image_id": "m1", "capability": "visual_pattern",
         "question": "q?", "choices": [], "answers": ["(B)"]},
    ]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))

    for prec, ans in [("16bit", ["(A)", "(B)"]), ("nf4", ["(A)", "(A)"])]:
        rows = [
            {"uid": m["uid"], "dataset": m["dataset"], "capability": m["capability"],
             "raw_prediction": a, "latency_s": 0.2, "first_token_margin": 0.9}
            for m, a in zip(manifest, ans)
        ]
        (out / f"{prec}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    df = analyze_cv_vision.compute_cv_deltas(out, data, n_boot=100)
    all_row = df[df["dataset"] == "all"].iloc[0]
    assert all_row["acc_16bit_pct"] == pytest.approx(100.0)
    assert all_row["acc_nf4_pct"] == pytest.approx(50.0)
    assert all_row["delta_pts"] == pytest.approx(50.0)
