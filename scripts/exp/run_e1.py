"""E1: measure nf4 and 16bit latency, peak memory, load time, and answer agreement on L4 setups.

Setups:
  a  1x L4 as-is (g2-standard-12): nf4 and 16bit each pinned to cuda:0.
  b  1x L4 memory-capped (g2-standard-12): device_map="auto" with max_memory (e.g. 14GiB GPU, 60GiB CPU).
  c  2x L4 dual-model cascade (g2-standard-24): nf4 on cuda:0 and 16bit on cuda:1 loaded together.

Usage:
  python scripts/exp/run_e1.py --config configs/exp/e1_l4.yaml --setup a --precision nf4
  python scripts/exp/run_e1.py --config configs/exp/e1_l4.yaml --setup b --precision 16bit
  python scripts/exp/run_e1.py --config configs/exp/e1_l4.yaml --setup c
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import signal
import sys
import time
import warnings
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

from fewerbits.config import load_config
from fewerbits.data import load_image, read_manifest
from fewerbits.model import audit_modules, quantization_config, reference_dtype
from fewerbits.scoring import score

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


def normalize_max_memory(raw: dict | None) -> dict | None:
    """Convert YAML max_memory keys like '0' or 0 into int GPU indices and 'cpu'."""
    if not raw:
        return None
    out = {}
    for k, v in raw.items():
        ks = str(k).strip()
        out[int(ks) if ks.isdigit() else ks] = v
    return out


def filter_records(records: list[dict], fold: str | None, limit: int | None = None) -> list[dict]:
    if fold:
        records = [r for r in records if r.get("fold") == fold]
    return records[:limit] if limit is not None else records


def load_done(out_path: Path) -> set[str]:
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


def environment(device_index: int = 0) -> dict:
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
        env["gpu"] = torch.cuda.get_device_name(device_index)
        env["gpu_index"] = device_index
        env["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(device_index).total_memory
    return env


class E1Runner:
    """Lightweight VQA runner supporting device_map='auto' + max_memory or specific GPU index."""

    def __init__(self, cfg: dict, precision: str, device_map, max_memory: dict | None = None,
                 cuda_index: int = 0):
        self.precision = precision
        self.dtype = reference_dtype()
        self.cuda_index = cuda_index
        gen = cfg["generation"]
        self.prompt_suffix = gen["prompt_suffix"]
        self.max_new_tokens = gen["max_new_tokens"]
        self.repetition_penalty = gen.get("repetition_penalty", 1.0)

        model_id = cfg["model"]["id"]
        processor_kwargs = cfg["model"].get("processor_kwargs") or {}
        qcfg = quantization_config(
            precision,
            self.dtype,
            skip_modules=cfg["quantization"].get("skip_modules"),
            nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False),
        )
        self.qconfig = qcfg

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(cuda_index)
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
        load_kwargs = {
            "torch_dtype": self.dtype,
            "quantization_config": qcfg,
            "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
            "device_map": device_map,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize(cuda_index)
        self.load_time_s = time.perf_counter() - t0
        self.load_peak_mem_bytes = (
            torch.cuda.max_memory_allocated(cuda_index) if torch.cuda.is_available() else None
        )
        self.input_device = self._resolve_input_device(cuda_index)

    def _resolve_input_device(self, cuda_index: int) -> torch.device:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        dmap = getattr(self.model, "hf_device_map", None)
        if dmap:
            for dev in dmap.values():
                if isinstance(dev, int):
                    return torch.device(f"cuda:{dev}")
                if isinstance(dev, str) and dev.startswith("cuda"):
                    return torch.device(dev)
        return torch.device(f"cuda:{cuda_index}")

    def describe(self) -> dict:
        dmap = getattr(self.model, "hf_device_map", None)
        return {
            "precision": self.precision,
            "compute_dtype": str(self.dtype),
            "quantization_config": self.qconfig.to_dict() if self.qconfig else None,
            "generation_config": self.model.generation_config.to_diff_dict(),
            "footprint_bytes": self.model.get_memory_footprint(),
            "load_time_s": self.load_time_s,
            "load_peak_mem_bytes": self.load_peak_mem_bytes,
            "hf_device_map": {str(k): str(v) for k, v in dmap.items()} if dmap else None,
            **audit_modules(self.model),
        }

    def _prompt(self, question: str) -> str:
        text = f"{question}\n{self.prompt_suffix}" if self.prompt_suffix else question
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def answer(self, image, question: str) -> dict:
        inputs = self.processor(text=[self._prompt(question)], images=[image], return_tensors="pt")
        inputs = inputs.to(self.input_device)
        n_in = inputs["input_ids"].shape[1]

        if self.input_device.type == "cuda":
            torch.cuda.synchronize(self.input_device)
        t0 = time.perf_counter()
        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            repetition_penalty=self.repetition_penalty,
            return_dict_in_generate=True,
        )
        if self.input_device.type == "cuda":
            torch.cuda.synchronize(self.input_device)
        latency = time.perf_counter() - t0

        new_tokens = out.sequences[0, n_in:]
        text = self.processor.batch_decode(new_tokens[None], skip_special_tokens=True)[0].strip()
        return {
            "raw_prediction": text,
            "latency_s": latency,
            "n_input_tokens": int(n_in),
            "n_output_tokens": int(new_tokens.shape[0]),
        }


def _run_stream(runner: E1Runner, records: list[dict], data_dir: Path, out_path: Path,
                meta_path: Path, cfg: dict, setup: str, extra_meta: dict | None = None) -> None:
    done = load_done(out_path)
    todo = [r for r in records if r["uid"] not in done]
    print(f"[{setup}/{runner.precision}] {len(done)} already done, {len(todo)} to run", flush=True)
    if not todo and meta_path.exists():
        print(f"Complete; skipping ({meta_path} exists)")
        return

    gen = cfg["generation"]
    if todo:
        warm_img = load_image(todo[0], data_dir)
        for _ in range(gen.get("warmup_steps", 2)):
            runner.answer(warm_img, todo[0]["question"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(runner.cuda_index)

    flush_every = gen.get("flush_every", 25)
    rows: list[dict] = []

    def flush():
        if not rows:
            return
        with out_path.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        rows.clear()

    def on_sigterm(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        for i, rec in enumerate(todo, 1):
            res = runner.answer(load_image(rec, data_dir), rec["question"])
            row = {
                "uid": rec["uid"],
                "dataset": rec["dataset"],
                "capability": rec["capability"],
                **res,
                "score": score(rec["dataset"], res["raw_prediction"], rec["answers"]),
            }
            rows.append(row)
            if len(rows) >= flush_every:
                flush()
            if i % 25 == 0 or i == len(todo):
                print(
                    f"[{setup}/{runner.precision}] {i}/{len(todo)} "
                    f"lat={res['latency_s']:.3f}s pred={res['raw_prediction']!r}",
                    flush=True,
                )
    finally:
        flush()

    meta = {
        "setup": setup,
        "model_id": cfg["model"]["id"],
        "config": cfg,
        "environment": environment(runner.cuda_index),
        "model": runner.describe(),
        "inference_peak_mem_bytes": (
            torch.cuda.max_memory_allocated(runner.cuda_index) if torch.cuda.is_available() else None
        ),
        "n_records": len(records),
        "resumed_from": len(done),
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out_path} and {meta_path}", flush=True)


def run_single(cfg: dict, setup: str, precision: str, records: list[dict], data_dir: Path,
               out_dir: Path) -> None:
    if setup == "a":
        device_map, max_memory = {"": 0}, None
    elif setup == "b":
        device_map = "auto"
        max_memory = normalize_max_memory(cfg["e1"]["offload_max_memory"])
    else:
        raise ValueError(f"run_single only handles setup a or b, got {setup!r}")

    out_path = out_dir / f"{setup}_{precision}.jsonl"
    meta_path = out_dir / f"{setup}_{precision}.meta.json"
    done = load_done(out_path)
    if len(done) >= len(records) and meta_path.exists():
        print(f"[{setup}/{precision}] Complete; not loading model ({meta_path} exists)")
        return

    silence_int8_cast_warning()
    runner = E1Runner(cfg, precision, device_map=device_map, max_memory=max_memory, cuda_index=0)
    silence_int8_cast_warning()
    _run_stream(runner, records, data_dir, out_path, meta_path, cfg, setup,
                extra_meta={"max_memory": {str(k): v for k, v in max_memory.items()} if max_memory else None})


def run_cascade_2gpu(cfg: dict, records: list[dict], data_dir: Path, out_dir: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("Setup c requires 2 CUDA GPUs (g2-standard-24)")

    nf4_out, nf4_meta = out_dir / "c_nf4.jsonl", out_dir / "c_nf4.meta.json"
    bit16_out, bit16_meta = out_dir / "c_16bit.jsonl", out_dir / "c_16bit.meta.json"
    if (len(load_done(nf4_out)) >= len(records) and nf4_meta.exists()
            and len(load_done(bit16_out)) >= len(records) and bit16_meta.exists()):
        print("[c] Complete; not loading models")
        return

    silence_int8_cast_warning()
    t_both = time.perf_counter()
    nf4_runner = E1Runner(cfg, "nf4", device_map={"": 0}, cuda_index=0)
    bit16_runner = E1Runner(cfg, "16bit", device_map={"": 1}, cuda_index=1)
    dual_load_s = time.perf_counter() - t_both
    silence_int8_cast_warning()

    extra = {
        "dual_resident": True,
        "dual_load_time_s": dual_load_s,
        "gpu0_load_peak_mem_bytes": nf4_runner.load_peak_mem_bytes,
        "gpu1_load_peak_mem_bytes": bit16_runner.load_peak_mem_bytes,
    }
    _run_stream(nf4_runner, records, data_dir, nf4_out, nf4_meta, cfg, "c", extra_meta=extra)
    _run_stream(bit16_runner, records, data_dir, bit16_out, bit16_meta, cfg, "c", extra_meta=extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/e1_l4.yaml")
    parser.add_argument("--setup", required=True, choices=["a", "b", "c"])
    parser.add_argument("--precision", choices=["nf4", "16bit"], default=None,
                        help="required for setups a and b")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    records = filter_records(read_manifest(data_dir / "manifest.jsonl"),
                             cfg["e1"].get("fold", "test"), args.limit)
    print(f"E1 setup={args.setup} | {len(records)} questions (fold={cfg['e1'].get('fold')})")

    if args.setup in ("a", "b"):
        if not args.precision:
            parser.error("--precision is required for setup a and b")
        run_single(cfg, args.setup, args.precision, records, data_dir, out_dir)
    else:
        run_cascade_2gpu(cfg, records, data_dir, out_dir)


if __name__ == "__main__":
    main()
