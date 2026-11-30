"""Run one precision over a manifest and save per-question outputs plus run metadata.

Run each precision in its own process so peak-memory numbers are not polluted
by a previously loaded model.

Outputs (in paths.outputs_dir):
    <precision>.jsonl            one row per question, incl. confidence fields
    <precision>.meta.json        environment, model audit, memory
    features/<precision>/*.npz   final-token hidden states (see fewerbits.features)

Rows and features are buffered and written together every `generation.flush_every`
questions (and on SIGTERM, e.g. Slurm preemption), so they stay in sync on resume.

Usage: python scripts/run_inference.py --config configs/pilot.yaml --precision nf4
"""

import argparse
import json
import logging
import platform
import signal
import sys
import warnings
from pathlib import Path

import torch
import transformers

from fewerbits.config import load_config
from fewerbits.data import load_image, read_manifest
from fewerbits.features import feature_dir, write_shard
from fewerbits.model import PRECISIONS, VQAModel
from fewerbits.scoring import score


# bitsandbytes LLM.int8 runs its matmuls in fp16 and warns on every call when activations are bf16
# (~800 lines per question). Recorded in the meta instead. Older bitsandbytes raises it through
# `warnings` (and transformers resets the "once" registry); 0.50 logs it through `logging`, so the
# warnings filter alone let ~17k lines through in job 47733. Both channels are filtered.
INT8_CAST_WARNING = "MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16"
warnings.filterwarnings("ignore", message=INT8_CAST_WARNING)


class _DropInt8CastWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return INT8_CAST_WARNING not in record.getMessage()


def silence_int8_cast_warning() -> None:
    """Drop the log record at its source logger (bitsandbytes*) and at any handler that could print it.

    A logger's own filters only see records logged to it directly, so the bitsandbytes loggers get
    the filter once they exist (call after the model is loaded); the root handlers and Python's
    last-resort stderr handler cover a logger with another name.
    """
    drop = _DropInt8CastWarning()
    loggers = [logging.getLogger(name) for name in list(logging.root.manager.loggerDict)
               if name.startswith("bitsandbytes")]
    for target in [*loggers, *logging.getLogger().handlers, logging.lastResort]:
        if target is not None and not any(isinstance(f, _DropInt8CastWarning) for f in target.filters):
            target.addFilter(drop)


def load_done(out_path: Path) -> set[str]:
    """uids already answered. Drops a truncated last line (job killed mid-write) so appends stay valid."""
    if not out_path.exists():
        return set()
    good, bad = [], 0
    for line in out_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        print(f"Dropping {bad} malformed line(s) from {out_path}")
        out_path.write_text("".join(json.dumps(r) + "\n" for r in good))
    return {r["uid"] for r in good}


def environment() -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda}
    try:
        import bitsandbytes

        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    args = parser.parse_args()
    cfg = load_config(args.config)

    data_dir = Path(cfg["paths"]["data_dir"])
    records = read_manifest(data_dir / "manifest.jsonl")[: args.limit]
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.precision}.jsonl"

    # Resume support for preempted jobs.
    done = load_done(out_path)
    todo = [r for r in records if r["uid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to run")
    meta_path = out_dir / f"{args.precision}.meta.json"
    if not todo and meta_path.exists():
        print(f"Complete; not loading the model ({meta_path} exists)")
        return

    gen = cfg["generation"]
    silence_int8_cast_warning()
    vqa = VQAModel(
        cfg["model"]["id"], args.precision,
        processor_kwargs=cfg["model"].get("processor_kwargs"),
        skip_modules=cfg["quantization"].get("skip_modules"),
        nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        prompt_suffix=gen["prompt_suffix"],
        max_new_tokens=gen["max_new_tokens"],
        repetition_penalty=gen.get("repetition_penalty", 1.0),
    )
    silence_int8_cast_warning()   # again: the bitsandbytes loggers exist now

    if todo:
        warm_image = load_image(todo[0], data_dir)
        for _ in range(gen.get("warmup_steps", 0)):
            vqa.answer(warm_image, todo[0]["question"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    feat_dir = feature_dir(out_dir, args.precision)
    flush_every = gen.get("flush_every", 25)
    rows, feats = [], []

    def flush():
        # Features first: a kill between the two writes leaves extra features, never missing ones.
        if not rows:
            return
        write_shard(feat_dir, [r["uid"] for r in rows], feats)
        with out_path.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        rows.clear()
        feats.clear()

    # Slurm sends SIGTERM before preempting/requeueing; turn it into SystemExit so `finally` flushes.
    # Later SIGTERMs are ignored so a second signal cannot interrupt the flush itself.
    def on_sigterm(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        for i, rec in enumerate(todo, 1):
            result = vqa.answer(load_image(rec, data_dir), rec["question"])
            feats.append(result.pop("hidden_state"))
            row = {"uid": rec["uid"], "dataset": rec["dataset"], "capability": rec["capability"],
                   **result, "score": score(rec["dataset"], result["raw_prediction"], rec["answers"])}
            rows.append(row)
            if len(rows) >= flush_every:
                flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[{args.precision}] {i}/{len(todo)}  last: {rec['question']!r} -> "
                      f"{result['raw_prediction']!r} (score {row['score']:.2f}, "
                      f"first-token logprob {row['first_token_logprob']:.2f})", flush=True)
    finally:
        flush()

    meta = {
        "model_id": cfg["model"]["id"],
        "config": cfg,
        "environment": environment(),
        "model": vqa.describe(),
        "inference_peak_mem_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "n_records": len(records),
        "resumed_from": len(done),
    }
    if args.precision == "int8" and vqa.dtype == torch.bfloat16:
        meta["note"] = f"{INT8_CAST_WARNING} (bitsandbytes; warning suppressed in the log)"
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out_path} and metadata")


if __name__ == "__main__":
    main()
