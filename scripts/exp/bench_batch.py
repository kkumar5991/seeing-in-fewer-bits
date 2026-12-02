"""E3: batched throughput benchmark across precisions (16bit, int8, nf4) and batch sizes (1, 4, 8, 16).

Uses left-padding, the same processor_kwargs, prompt_suffix, greedy decoding, and max_new_tokens
as scripts/run_inference.py, on the first 256 questions of the test fold.

Usage:
  python scripts/exp/bench_batch.py --config configs/exp/e3_batch.yaml --precision nf4 --out outputs/exp_batch_a100
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import platform
import time
import warnings
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

from fewerbits.config import load_config
from fewerbits.data import load_image, read_manifest
from fewerbits.model import PRECISIONS, audit_modules, quantization_config, reference_dtype
from fewerbits.scoring import clean_prediction, normalize_answer, score

GiB = 1024**3
INT8_CAST_WARNING = "MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16"
warnings.filterwarnings("ignore", message=INT8_CAST_WARNING)


class _DropInt8CastWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return INT8_CAST_WARNING not in record.getMessage()


def silence_int8_cast_warning() -> None:
    drop = _DropInt8CastWarning()
    loggers = [logging.getLogger(name) for name in list(logging.root.manager.loggerDict)
               if name.startswith("bitsandbytes")]
    for target in [*loggers, *logging.getLogger().handlers, logging.lastResort]:
        if target is not None and not any(isinstance(f, _DropInt8CastWarning) for f in target.filters):
            target.addFilter(drop)


def select_questions(manifest_path: Path, fold: str | None, n_questions: int) -> list[dict]:
    records = read_manifest(manifest_path)
    if fold:
        records = [r for r in records if r.get("fold") == fold]
    return records[:n_questions]


def chunked(items: list, batch_size: int) -> list[list]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def format_prompt(processor, question: str, prompt_suffix: str) -> str:
    text = f"{question}\n{prompt_suffix}" if prompt_suffix else question
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_left_padded_batch(processor, images: list, questions: list[str], prompt_suffix: str):
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    prompts = [format_prompt(processor, q, prompt_suffix) for q in questions]
    return processor(text=prompts, images=images, padding=True, return_tensors="pt")


def compute_agreement_vs_bs1(rows: list[dict], bs1_rows: list[dict]) -> tuple[float, float]:
    by_uid = {r["uid"]: r["raw_prediction"] for r in bs1_rows}
    pairs = [(r["raw_prediction"], by_uid[r["uid"]]) for r in rows if r["uid"] in by_uid]
    if not pairs:
        return float("nan"), float("nan")
    raw_eq = sum(a == b for a, b in pairs) / len(pairs)
    norm_eq = sum(
        normalize_answer(clean_prediction(a)) == normalize_answer(clean_prediction(b))
        for a, b in pairs
    ) / len(pairs)
    return 100.0 * raw_eq, 100.0 * norm_eq


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }
    try:
        import bitsandbytes

        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return env


@torch.inference_mode()
def run_batch_size(model, processor, device: torch.device, records: list[dict], images_by_uid: dict,
                   cfg: dict, batch_size: int, warmup_batches: int) -> tuple[list[dict], dict]:
    gen = cfg["generation"]
    prompt_suffix = gen["prompt_suffix"]
    max_new_tokens = gen["max_new_tokens"]
    rep_penalty = gen.get("repetition_penalty", 1.0)
    batches = chunked(records, batch_size)

    # Warmup before timing & memory measurement
    for wb in batches[:warmup_batches]:
        w_inputs = prepare_left_padded_batch(
            processor, [images_by_uid[r["uid"]] for r in wb],
            [r["question"] for r in wb], prompt_suffix,
        ).to(device)
        _ = model.generate(
            **w_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=rep_penalty,
        )
        del w_inputs
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    rows = []
    t0 = time.perf_counter()
    for batch in batches:
        inputs = prepare_left_padded_batch(
            processor, [images_by_uid[r["uid"]] for r in batch],
            [r["question"] for r in batch], prompt_suffix,
        ).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=rep_penalty,
        )
        gen_tokens = out[:, prompt_len:]
        texts = processor.batch_decode(gen_tokens, skip_special_tokens=True)
        for rec, text in zip(batch, texts):
            pred = text.strip()
            rows.append({
                "uid": rec["uid"],
                "dataset": rec["dataset"],
                "capability": rec["capability"],
                "raw_prediction": pred,
                "score": score(rec["dataset"], pred, rec["answers"]),
            })
        del inputs, out, gen_tokens

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    peak_b = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    stats = {
        "status": "ok",
        "batch_size": batch_size,
        "n_questions": len(rows),
        "total_time_s": total_s,
        "q_per_s": len(rows) / total_s if total_s > 0 else float("nan"),
        "latency_s_per_q": total_s / len(rows) if rows else float("nan"),
        "peak_mem_bytes": peak_b,
        "peak_mem_GiB": peak_b / GiB if peak_b is not None else None,
        "accuracy_pct": 100.0 * sum(r["score"] for r in rows) / len(rows) if rows else float("nan"),
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/e3_batch.yaml")
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--n-questions", type=int, default=None)
    parser.add_argument("--out", default=None, help="output directory (default: outputs/exp_batch_<gpu>)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    e3_cfg = cfg["e3"]
    batch_sizes = sorted(args.batch_sizes or e3_cfg["batch_sizes"])
    n_questions = args.n_questions or e3_cfg["n_questions"]
    warmup_batches = e3_cfg.get("warmup_batches", 1)

    env = environment()
    gpu_name = env.get("gpu", "cpu")
    gpu_tag = "a100" if "a100" in gpu_name.lower() else "l4" if "l4" in gpu_name.lower() else "gpu"
    out_dir = Path(args.out or f"{cfg['paths']['outputs_dir']}_{gpu_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(cfg["paths"]["data_dir"])
    records = select_questions(data_dir / "manifest.jsonl", e3_cfg.get("fold", "test"), n_questions)
    images_by_uid = {r["uid"]: load_image(r, data_dir) for r in records}
    print(f"E3 precision={args.precision} | gpu={gpu_name} | n={len(records)} | batches={batch_sizes}")

    dtype = reference_dtype()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    qcfg = quantization_config(
        args.precision,
        dtype,
        skip_modules=cfg["quantization"].get("skip_modules"),
        nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False),
    )

    silence_int8_cast_warning()
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(cfg["model"]["id"], **(cfg["model"].get("processor_kwargs") or {}))
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"]["id"],
        torch_dtype=dtype,
        quantization_config=qcfg,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        device_map={"": 0 if device.type == "cuda" else "cpu"},
    ).eval()
    load_time_s = time.perf_counter() - t_load
    silence_int8_cast_warning()

    model_audit = audit_modules(model)
    footprint_bytes = model.get_memory_footprint()

    bs1_rows = None
    bs1_jsonl = out_dir / f"{args.precision}_bs1.jsonl"
    if bs1_jsonl.exists():
        bs1_rows = [json.loads(line) for line in bs1_jsonl.read_text().splitlines() if line.strip()]

    oom_hit = False
    for bs in batch_sizes:
        meta_path = out_dir / f"{args.precision}_bs{bs}.meta.json"
        jsonl_path = out_dir / f"{args.precision}_bs{bs}.jsonl"
        if meta_path.exists() and json.loads(meta_path.read_text()).get("status") in ("ok", "oom"):
            existing = json.loads(meta_path.read_text())
            print(f"[{args.precision} bs={bs}] already complete ({existing['status']}); skipping")
            if bs == 1 and jsonl_path.exists():
                bs1_rows = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
            if existing["status"] == "oom":
                oom_hit = True
            continue

        if oom_hit:
            meta = {
                "precision": args.precision,
                "model_id": cfg["model"]["id"],
                "environment": env,
                "status": "oom",
                "note": "skipped because smaller batch size already OOMed",
                "batch_size": bs,
                "n_questions": len(records),
                "q_per_s": None,
                "peak_mem_GiB": None,
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            print(f"[{args.precision} bs={bs}] skipped after smaller-batch OOM")
            continue

        try:
            rows, stats = run_batch_size(model, processor, device, records, images_by_uid,
                                         cfg, bs, warmup_batches)
            jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            if bs == 1:
                bs1_rows = rows
            if bs1_rows is not None:
                raw_pct, norm_pct = compute_agreement_vs_bs1(rows, bs1_rows)
            else:
                raw_pct, norm_pct = float("nan"), float("nan")
            meta = {
                "precision": args.precision,
                "model_id": cfg["model"]["id"],
                "environment": env,
                "load_time_s": load_time_s,
                "footprint_bytes": footprint_bytes,
                "model_audit": model_audit,
                **stats,
                "identical_raw_pct_vs_bs1": raw_pct,
                "identical_norm_pct_vs_bs1": norm_pct,
            }
            meta_path.write_text(json.dumps(meta, indent=2, default=str))
            print(
                f"[{args.precision} bs={bs}] {stats['q_per_s']:.2f} q/s | "
                f"peak={stats['peak_mem_GiB']:.2f} GiB | "
                f"acc={stats['accuracy_pct']:.1f}% | eq_bs1={norm_pct:.2f}%",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            oom_hit = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            meta = {
                "precision": args.precision,
                "model_id": cfg["model"]["id"],
                "environment": env,
                "status": "oom",
                "error": str(exc).splitlines()[0],
                "batch_size": bs,
                "n_questions": len(records),
                "q_per_s": None,
                "peak_mem_GiB": None,
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            print(f"[{args.precision} bs={bs}] OOM: {meta['error']}", flush=True)


if __name__ == "__main__":
    main()
