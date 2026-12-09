"""Experiment 1: swap visual tokens between a 16-bit and an nf4 model, and test matched noise.

Both models are loaded on one GPU (Qwen3-VL-8B: ~17 + ~7 GiB). For each question, every cell is a
greedy answer from one language model (L16 / L4) given one set of visual tokens:

  L16_V16, L4_V4     the plain 16-bit and nf4 answers (their visual tokens are captured)
  L16_V4             16-bit language model, tokens from the 4-bit vision tower
  L4_V16             4-bit language model, tokens from the 16-bit vision tower
  L16_N<s>, L4_N<s>  16-bit tokens plus random noise, per token s x as large as the real error

plus how far the 4-bit vision tower moved the tokens (drift_*). Scores are computed later by
scripts/exp/analyze_mechanism.py from the manifest.

  python scripts/exp/run_mechanism.py --config configs/main.yaml
  python scripts/exp/run_mechanism.py --config configs/exp/cv_vision_qwen25vl7b.yaml --datasets mmvp --limit 20

Output: outputs/exp_mech_<set>_<model>[__<datasets>]/mech.jsonl (+ meta.json); resumes per question.
"""

from __future__ import annotations

import argparse
import json
import platform
import signal
import sys
import time
from pathlib import Path

import torch
import transformers

from fewerbits.config import load_config
from fewerbits.data import load_image, read_manifest
from fewerbits.mechanism import VisualTap, drift_stats, matched_noise, seed_for
from fewerbits.model import VQAModel

KEEP = ("raw_prediction", "first_token_margin", "first_token_logprob", "logprob_mean", "latency_s")


def out_dir_for(cfg: dict, datasets: list[str] | None = None) -> Path:
    """outputs/exp_mech_<set>_<model>, plus __<datasets> for a chunk (each chunk its own folder,
    so chunks can run as parallel jobs; analyze_mechanism.py merges them)."""
    tag = Path(cfg["paths"]["outputs_dir"]).name.removeprefix("exp_")   # main_qwen3vl8b, cv_vision_qwen3vl8b
    suffix = "__" + "-".join(sorted(datasets)) if datasets else ""
    return Path("outputs") / f"exp_mech_{tag}{suffix}"


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    good = []
    for line in path.read_text().splitlines():
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    path.write_text("".join(json.dumps(r) + "\n" for r in good))
    return {r["uid"] for r in good}


def cell(res: dict) -> dict:
    return {k: res.get(k) for k in KEEP}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--precision", default="pair", choices=["pair"],
                        help="always 16bit + nf4 (accepted for HPC/exp run-file compatibility)")
    parser.add_argument("--datasets", nargs="*", default=None, help="only these datasets")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--noise-scales", type=float, nargs="+", default=[1.0, 3.0])
    parser.add_argument("--low", default="nf4", help="low precision (16bit only for CPU tests)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    records = read_manifest(data_dir / "manifest.jsonl")
    if args.datasets:
        records = [r for r in records if r["dataset"] in set(args.datasets)]
    records = records[: args.limit]
    out_dir = Path(args.out) if args.out else out_dir_for(cfg, args.datasets)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mech.jsonl"
    done = load_done(out_path)
    todo = [r for r in records if r["uid"] not in done]
    print(f"[mech] {args.config}: {len(done)} done, {len(todo)} to run -> {out_dir}", flush=True)
    if not todo and (out_dir / "meta.json").exists():
        print("Complete; not loading the models.")
        return

    gen = cfg["generation"]
    kw = dict(processor_kwargs=cfg["model"].get("processor_kwargs"),
              attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
              prompt_suffix=gen["prompt_suffix"], max_new_tokens=gen["max_new_tokens"],
              repetition_penalty=gen.get("repetition_penalty", 1.0))
    # Full nf4 on purpose: the swap needs the 4-bit vision tower and the 4-bit language model.
    hi = VQAModel(cfg["model"]["id"], "16bit", **kw)
    lo = VQAModel(cfg["model"]["id"], args.low, nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False), **kw)
    t_hi, t_lo = VisualTap(hi.model), VisualTap(lo.model)
    print(f"Vision module: {t_hi.name}; GPU memory after loading: "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else f"Vision module: {t_hi.name}",
          flush=True)

    rows, n_written = [], 0

    def flush():
        nonlocal rows, n_written
        if rows:
            with out_path.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            n_written += len(rows)
            rows = []

    def on_sigterm(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_sigterm)
    t0 = time.time()
    try:
        for i, rec in enumerate(todo, 1):
            image, q = load_image(rec, data_dir), rec["question"]
            cells = {}
            with t_hi.capture():
                cells["L16_V16"] = cell(hi.answer(image, q))
            v16 = t_hi.captured
            with t_lo.capture():
                cells["L4_V4"] = cell(lo.answer(image, q))
            v4 = t_lo.captured
            with t_hi.replace(v4):
                cells["L16_V4"] = cell(hi.answer(image, q))
            with t_lo.replace(v16):
                cells["L4_V16"] = cell(lo.answer(image, q))
            for s in args.noise_scales:
                noisy = matched_noise(v16, v4, s, seed=seed_for(rec["uid"], salt=int(s * 1000)))
                tag = f"N{s:g}"
                with t_hi.replace(noisy):
                    cells[f"L16_{tag}"] = cell(hi.answer(image, q))
                with t_lo.replace(noisy):
                    cells[f"L4_{tag}"] = cell(lo.answer(image, q))
            drift = drift_stats(v16, v4)
            rows.append({"uid": rec["uid"], "dataset": rec["dataset"], "capability": rec.get("capability"),
                         **drift, "cells": cells})
            if len(rows) >= 10:
                flush()
            if i % 25 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"[mech] {i}/{len(todo)}  {rate:.1f} s/question  last: {q[:50]!r} -> "
                      f"16/16 {cells['L16_V16']['raw_prediction']!r} | 4/4 {cells['L4_V4']['raw_prediction']!r} | "
                      f"drift {drift['drift_rel_main']:.3f}", flush=True)
    finally:
        flush()

    meta = {
        "config": args.config, "model_id": cfg["model"]["id"], "data_dir": str(data_dir),
        "noise_scales": args.noise_scales, "low": args.low, "vision_module": t_hi.name,
        "n_records": len(records), "n_written_this_run": n_written,
        "cells": {"L16_V16": "16-bit", "L4_V4": "nf4", "L16_V4": "16-bit LM + 4-bit vision tokens",
                  "L4_V16": "4-bit LM + 16-bit vision tokens",
                  **{f"L{b}_N{s:g}": f"{b}-bit LM + 16-bit tokens + matched noise x{s:g}"
                     for b in (16, 4) for s in args.noise_scales}},
        "models": {"16bit": hi.describe(), args.low: lo.describe()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out_path} ({n_written} new rows) and meta.json")


if __name__ == "__main__":
    main()
