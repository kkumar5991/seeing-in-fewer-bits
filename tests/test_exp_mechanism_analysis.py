import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_mechanism as am  # noqa: E402

CELLS = ["L16_V16", "L4_V4", "L16_V4", "L4_V16", "L16_N1", "L4_N1", "L16_N3", "L4_N3"]


def _run(tmp_path, answers_by_q, name="exp_mech_main_qwen3vl8b", first=0):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    man = [{"uid": f"gqa:{i}", "dataset": "gqa", "image_id": str(i), "question": "q?", "answers": ["red"]}
           for i in range(first + len(answers_by_q))]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in man))
    run = tmp_path / name
    run.mkdir()
    rows = [{"uid": f"gqa:{i}", "dataset": "gqa", "capability": "attribute", "drift_rel_main": 0.1 * (i + 1),
             "cells": {c: {"raw_prediction": a[c], "first_token_margin": 0.5 if c.startswith("L16") else 0.4}
                       for c in CELLS}}
            for i, a in enumerate(answers_by_q, start=first)]
    (run / "mech.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "meta.json").write_text(json.dumps({"model_id": "Qwen/Qwen3-VL-8B-Instruct", "data_dir": str(data),
                                               "noise_scales": [1.0, 3.0], "environment": {"gpu": "test"}}))
    return run


def test_interaction_amplification_and_structure(tmp_path):
    right = {c: "red" for c in CELLS}
    # Question 0 compounds: each error alone is harmless, together they flip the answer;
    # random noise also hurts the 4-bit LM only. Questions 1-3 are always right.
    q0 = {**right, "L4_V4": "blue", "L4_N1": "blue"}
    run = _run(tmp_path, [q0, right, right, right])
    w, meta = am.load_run(run)
    assert am.run_label(run, meta) == ("Qwen3-VL-8B", "main", "qwen3vl8b")
    r = am.analyze(w, ["1", "3"])
    assert r["n"] == 4 and r["acc_L16_V16"] == 100 and r["acc_L4_V4"] == 75
    assert r["interaction"]["mean"] == pytest.approx(25)
    assert r["real_drop_L16"]["mean"] == 0 and r["real_drop_L4"]["mean"] == pytest.approx(25)
    assert r["amplification_noise1"]["mean"] == pytest.approx(25) and r["amplification_noise3"]["mean"] == 0
    assert r["structure_L4"]["mean"] == 0           # real error and equal-size noise hurt the same here
    assert r["margin_gap"]["mean"] == pytest.approx(-0.1)
    assert r["nf4_flip_pct"] == 25 and "drift_flip_spearman" in r


def test_main_writes_report(tmp_path, monkeypatch):
    right = {c: "red" for c in CELLS}
    run = _run(tmp_path, [{**right, "L4_V4": "blue"}, right, right, right, right])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_mechanism.py", str(run), "--out", str(tmp_path / "mech_out")])
    am.main()
    md = (tmp_path / "mech_out" / "mechanism.md").read_text()
    assert "Qwen3-VL-8B · main" in md and "interaction" in md
    assert (tmp_path / "mech_out" / "mechanism.png").exists()


def test_chunks_of_one_run_are_merged(tmp_path, monkeypatch):
    right = {c: "red" for c in CELLS}
    a = _run(tmp_path, [{**right, "L4_V4": "blue"}, right], name="exp_mech_main_qwen3vl8b__gqa")
    b = _run(tmp_path, [right, right], name="exp_mech_main_qwen3vl8b__textvqa", first=2)
    assert am.run_label(a, {"model_id": "Qwen/Qwen3-VL-8B-Instruct"})[2] == "qwen3vl8b"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_mechanism.py", str(a), str(b), "--out", str(tmp_path / "o")])
    am.main()
    md = (tmp_path / "o" / "mechanism.md").read_text()
    assert md.count("## Qwen3-VL-8B · main (4 questions") == 1
