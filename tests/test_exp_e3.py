import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

import analyze_e3  # noqa: E402


def test_collect_and_max_batch(tmp_path):
    a100_dir = tmp_path / "exp_batch_a100"
    l4_dir = tmp_path / "exp_batch_l4"
    a100_dir.mkdir()
    l4_dir.mkdir()

    for gpu, d, max_ok_16 in [("NVIDIA A100-SXM4-40GB", a100_dir, 16), ("NVIDIA L4", l4_dir, 4)]:
        for prec in ("16bit", "int8", "nf4"):
            for bs in (1, 4, 8, 16):
                ok = not (prec == "16bit" and bs > max_ok_16)
                meta = {
                    "precision": prec,
                    "batch_size": bs,
                    "status": "ok" if ok else "oom",
                    "n_questions": 256,
                    "q_per_s": float(bs * 2.0) if ok else None,
                    "latency_s_per_q": float(0.5 / bs) if ok else None,
                    "peak_mem_GiB": float(10.0 + bs * 0.5) if ok else None,
                    "accuracy_pct": 75.0 if ok else None,
                    "identical_raw_pct_vs_bs1": 100.0 if ok else None,
                    "identical_norm_pct_vs_bs1": 100.0 if ok else None,
                    "environment": {"gpu": gpu},
                }
                (d / f"{prec}_bs{bs}.meta.json").write_text(json.dumps(meta))

    df = analyze_e3.collect_runs([a100_dir, l4_dir])
    mx = analyze_e3.max_batch_table(df).set_index(["gpu", "precision"])
    assert mx.loc[("NVIDIA L4", "16bit"), "largest_batch_fit"] == 4
    assert mx.loc[("NVIDIA A100-SXM4-40GB", "16bit"), "largest_batch_fit"] == 16


def test_analyze_e3_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("tabulate")
    a100_dir = tmp_path / "exp_batch_a100"
    l4_dir = tmp_path / "exp_batch_l4"
    out_dir = tmp_path / "summary"
    a100_dir.mkdir()
    l4_dir.mkdir()

    for gpu, d, max_ok_16 in [("NVIDIA A100-SXM4-40GB", a100_dir, 16), ("NVIDIA L4", l4_dir, 4)]:
        for prec in ("16bit", "int8", "nf4"):
            for bs in (1, 4, 8, 16):
                ok = not (prec == "16bit" and bs > max_ok_16)
                meta = {
                    "precision": prec,
                    "batch_size": bs,
                    "status": "ok" if ok else "oom",
                    "n_questions": 256,
                    "q_per_s": float(bs * 2.0) if ok else None,
                    "latency_s_per_q": float(0.5 / bs) if ok else None,
                    "peak_mem_GiB": float(10.0 + bs * 0.5) if ok else None,
                    "accuracy_pct": 75.0 if ok else None,
                    "identical_raw_pct_vs_bs1": 100.0 if ok else None,
                    "identical_norm_pct_vs_bs1": 100.0 if ok else None,
                    "environment": {"gpu": gpu},
                }
                (d / f"{prec}_bs{bs}.meta.json").write_text(json.dumps(meta))

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/exp/analyze_e3.py"),
         "--inputs", str(a100_dir), str(l4_dir), "--out", str(out_dir)],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in ["e3.md", "e3_throughput.csv", "e3_max_batch.csv", "e3_throughput_vs_batch.png"]:
        assert (out_dir / fname).exists(), fname

    mx = pd.read_csv(out_dir / "e3_max_batch.csv").set_index(["gpu", "precision"])
    assert mx.loc[("NVIDIA L4", "16bit"), "largest_batch_fit"] == 4
    assert mx.loc[("NVIDIA A100-SXM4-40GB", "16bit"), "largest_batch_fit"] == 16
