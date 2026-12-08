import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_e2  # noqa: E402


def _write_run(out_dir: Path, precision: str, preds: dict[str, str], vision_linear: int,
               vision_4bit: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{precision}.jsonl").open("w") as f:
        for uid, pred in preds.items():
            f.write(json.dumps({
                "uid": uid, "dataset": "gqa", "capability": "attribute",
                "raw_prediction": pred, "latency_s": 0.2, "n_input_tokens": 100,
                "first_token_margin": 0.9, "score": 0.0,
            }) + "\n")
    (out_dir / f"{precision}.meta.json").write_text(json.dumps({
        "environment": {"gpu": "NVIDIA A100-SXM4-40GB"},
        "model": {
            "footprint_bytes": 6 * 1024**3,
            "load_time_s": 10.0,
            "linear_counts": {
                "vision": {
                    **({"Linear": vision_linear} if vision_linear else {}),
                    **({"Linear4bit": vision_4bit} if vision_4bit else {}),
                },
                "language": {"Linear4bit": 252} if precision != "16bit" else {"Linear": 252},
            },
        },
        "inference_peak_mem_bytes": 7 * 1024**3,
    }))


def test_analyze_e2_tables(tmp_path):
    data = tmp_path / "data"
    main_out = tmp_path / "main_out"
    v16_out = tmp_path / "v16_out"
    data.mkdir()

    manifest = [
        {"uid": f"gqa:{i}", "image_id": f"img{i}", "question": "color?",
         "answers": ["red"], "meta": {"semantic": "attr"}, "fold": "test"}
        for i in range(6)
    ]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))

    _write_run(main_out, "16bit", {f"gqa:{i}": "red" for i in range(6)}, 116, 0)
    _write_run(main_out, "nf4", {f"gqa:{i}": "blue" if i < 3 else "red" for i in range(6)}, 0, 116)
    _write_run(v16_out, "nf4", {f"gqa:{i}": "red" for i in range(6)}, 116, 0)

    main_cfg = tmp_path / "main.yaml"
    main_cfg.write_text(f"model: {{id: Qwen/Qwen3-VL-8B-Instruct}}\npaths: {{data_dir: {data}, outputs_dir: {main_out}}}\n")
    v16_cfg = tmp_path / "v16.yaml"
    v16_cfg.write_text(f"model: {{id: Qwen/Qwen3-VL-8B-Instruct}}\npaths: {{data_dir: {data}, outputs_dir: {v16_out}}}\n")

    deltas, comp, res = analyze_e2.analyze_models([(str(main_cfg), str(v16_cfg))], n_boot=100)
    assert len(deltas) > 0
    row = comp[comp["dataset"] == "all"].iloc[0]
    assert row["delta_nf4"] == pytest.approx(0.5)
    assert row["delta_vision16"] == pytest.approx(0.0)
    assert row["recovery"] == pytest.approx(0.5)
    res_i = res.set_index("precision")
    assert bool(res_i.loc["nf4_vision16", "vision_unquantized_ok"]) is True
    assert bool(res_i.loc["nf4", "vision_unquantized_ok"]) is False


def test_analyze_e2_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("tabulate")
    data = tmp_path / "data"
    main_out = tmp_path / "main_out"
    v16_out = tmp_path / "v16_out"
    res_dir = tmp_path / "res"
    data.mkdir()

    manifest = [
        {"uid": f"gqa:{i}", "image_id": f"img{i}", "question": "color?",
         "answers": ["red"], "meta": {"semantic": "attr"}, "fold": "test"}
        for i in range(6)
    ]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))

    _write_run(main_out, "16bit", {f"gqa:{i}": "red" for i in range(6)}, 116, 0)
    _write_run(main_out, "nf4", {f"gqa:{i}": "blue" if i < 3 else "red" for i in range(6)}, 0, 116)
    _write_run(v16_out, "nf4", {f"gqa:{i}": "red" for i in range(6)}, 116, 0)

    main_cfg = tmp_path / "main.yaml"
    main_cfg.write_text(f"model: {{id: Qwen/Qwen3-VL-8B-Instruct}}\npaths: {{data_dir: {data}, outputs_dir: {main_out}}}\n")
    v16_cfg = tmp_path / "v16.yaml"
    v16_cfg.write_text(f"model: {{id: Qwen/Qwen3-VL-8B-Instruct}}\npaths: {{data_dir: {data}, outputs_dir: {v16_out}}}\n")

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/exp/analyze_e2.py"),
         "--pairs", f"{main_cfg},{v16_cfg}", "--out", str(res_dir), "--n-boot", "100"],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in ["e2.md", "deltas.csv", "comparison.csv", "resources.csv", "delta_comparison.png"]:
        assert (res_dir / fname).exists(), fname

    comp = pd.read_csv(res_dir / "comparison.csv")
    row = comp[comp["dataset"] == "all"].iloc[0]
    assert row["delta_nf4"] == pytest.approx(0.5)
    assert row["delta_vision16"] == pytest.approx(0.0)
    assert row["recovery"] == pytest.approx(0.5)

    res = pd.read_csv(res_dir / "resources.csv").set_index("precision")
    assert bool(res.loc["nf4_vision16", "vision_unquantized_ok"]) is True
    assert bool(res.loc["nf4", "vision_unquantized_ok"]) is False
