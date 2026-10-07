"""Load a VLM at a given precision, audit which modules were quantized, and answer questions."""

from __future__ import annotations

import time
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

PRECISIONS = ("16bit", "int8", "nf4")
LINEAR_CLASSES = {"Linear", "Linear8bitLt", "Linear4bit"}


def reference_dtype() -> torch.dtype:
    """BF16 where the GPU supports it (Ampere+), FP16 otherwise (e.g. T4, V100)."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def quantization_config(precision: str, dtype: torch.dtype, skip_modules=None,
                        nf4_double_quant: bool = False) -> BitsAndBytesConfig | None:
    # An explicit skip list replaces transformers' default (which keeps lm_head
    # in 16-bit), so lm_head is re-added to keep that behavior.
    skip = sorted(set(skip_modules) | {"lm_head"}) if skip_modules else None
    if precision == "16bit":
        return None
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    if precision == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=nf4_double_quant,
            llm_int8_skip_modules=skip,
        )
    raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")


def _component(module_name: str) -> str:
    if "visual" in module_name or "vision" in module_name:
        return "vision"
    if module_name.endswith("lm_head"):
        return "lm_head"
    return "language"


def audit_modules(model) -> dict:
    """Count linear layers per component and class, and list those left in 16-bit."""
    counts: dict[str, Counter] = defaultdict(Counter)
    unquantized: dict[str, list[str]] = defaultdict(list)
    for name, module in model.named_modules():
        cls = type(module).__name__
        if cls not in LINEAR_CLASSES:
            continue
        comp = _component(name)
        counts[comp][cls] += 1
        if cls == "Linear":
            unquantized[comp].append(name)
    return {
        "linear_counts": {c: dict(v) for c, v in counts.items()},
        "unquantized_linear": dict(unquantized),
    }


class VQAModel:
    def __init__(self, model_id: str, precision: str, processor_kwargs: dict | None = None,
                 skip_modules=None, nf4_double_quant: bool = False,
                 attn_implementation: str = "sdpa", prompt_suffix: str = "",
                 max_new_tokens: int = 16):
        if not torch.cuda.is_available() and precision != "16bit":
            raise RuntimeError("bitsandbytes int8/nf4 inference requires a CUDA GPU")
        self.precision = precision
        self.dtype = reference_dtype()
        self.prompt_suffix = prompt_suffix
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.qconfig = quantization_config(precision, self.dtype, skip_modules, nf4_double_quant)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id, **(processor_kwargs or {}))
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            quantization_config=self.qconfig,
            attn_implementation=attn_implementation,
            # Pin to one device: CPU offload would silently distort memory/latency numbers.
            device_map={"": self.device.index if self.device.type == "cuda" else "cpu"},
        ).eval()
        self.load_time_s = time.perf_counter() - t0
        self.load_peak_mem_bytes = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        )

    def describe(self) -> dict:
        return {
            "precision": self.precision,
            "compute_dtype": str(self.dtype),
            "quantization_config": self.qconfig.to_dict() if self.qconfig else None,
            "footprint_bytes": self.model.get_memory_footprint(),
            "load_time_s": self.load_time_s,
            "load_peak_mem_bytes": self.load_peak_mem_bytes,
            **audit_modules(self.model),
        }

    def _prompt(self, question: str) -> str:
        text = f"{question}\n{self.prompt_suffix}" if self.prompt_suffix else question
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def answer(self, image, question: str) -> dict:
        inputs = self.processor(text=[self._prompt(question)], images=[image], return_tensors="pt")
        inputs = inputs.to(self.device)
        n_in = inputs["input_ids"].shape[1]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0

        new_tokens = out[:, n_in:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        return {
            "raw_prediction": text,
            "latency_s": latency,
            "n_input_tokens": int(n_in),
            "n_output_tokens": int(new_tokens.shape[1]),
        }
