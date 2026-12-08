"""Load a VLM at a given precision, audit which modules were quantized, and answer questions.

Each answer also returns router features that are available at inference time:
answer confidence (token log-probs under the raw logits) and the language model's
final-layer hidden state at the last prompt token (the prefill), captured with a
forward hook so generation itself is unchanged.
"""

from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np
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


def find_text_model(model) -> tuple[str, torch.nn.Module]:
    """Locate the language model's decoder stack (the module with embed_tokens, layers, norm).

    Searching by structure instead of attribute path covers both transformers layouts
    for Qwen2.5-VL: `model.model` (<=4.51) and `model.model.language_model` (>=4.52),
    and Qwen3-VL (`model.model.language_model`).
    """
    for name, module in model.named_modules():
        if all(hasattr(module, a) for a in ("embed_tokens", "layers", "norm")):
            return name, module
    raise RuntimeError("could not find the language model (embed_tokens/layers/norm) in this model")


def answer_confidence(step_logits: torch.Tensor, token_ids: torch.Tensor,
                      ignore_ids: Iterable[int] = ()) -> dict:
    """Confidence features for one generated answer.

    step_logits: (T, V) raw logits for each generated step. token_ids: (T,) generated tokens.
    Raw logits are used, not the processed scores, so the model's generation_config
    (e.g. repetition_penalty) does not distort the probabilities.
    ignore_ids (EOS/pad) are excluded from the answer-level statistics.
    """
    logp = torch.log_softmax(step_logits.float(), dim=-1)
    tok_lp = logp.gather(1, token_ids.long()[:, None]).squeeze(1)
    ignore = torch.tensor(sorted(set(ignore_ids)), dtype=torch.long, device=token_ids.device)
    answer_lp = tok_lp[~torch.isin(token_ids.long(), ignore)]

    first_p = logp[0].exp()
    top2 = first_p.topk(2).values
    has_answer = answer_lp.numel() > 0
    return {
        "logprob_mean": float(answer_lp.mean()) if has_answer else None,
        "logprob_min": float(answer_lp.min()) if has_answer else None,
        "logprob_sum": float(answer_lp.sum()) if has_answer else None,
        "first_token_logprob": float(tok_lp[0]),
        "first_token_margin": float(top2[0] - top2[1]),
        "first_token_entropy": float(torch.special.entr(first_p).sum()),
    }


class VQAModel:
    def __init__(self, model_id: str, precision: str, processor_kwargs: dict | None = None,
                 skip_modules=None, nf4_double_quant: bool = False,
                 attn_implementation: str = "sdpa", prompt_suffix: str = "",
                 max_new_tokens: int = 16, repetition_penalty: float = 1.0):
        if not torch.cuda.is_available() and precision != "16bit":
            raise RuntimeError("bitsandbytes int8/nf4 inference requires a CUDA GPU")
        self.precision = precision
        self.dtype = reference_dtype()
        kaggle_t4 = os.getenv("MMVP_KAGGLE") == "1" and "T4" in torch.cuda.get_device_name(0)
        if kaggle_t4:
            self.dtype = torch.float16
        self.prompt_suffix = prompt_suffix
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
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
            device_map="balanced" if kaggle_t4 and precision == "16bit" else
                       {"": self.device.index if self.device.type == "cuda" else "cpu"},
        ).eval()
        self.load_time_s = time.perf_counter() - t0
        self.load_peak_mem_bytes = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        )

        eos = self.model.generation_config.eos_token_id
        eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
        pad = self.model.generation_config.pad_token_id
        self.ignore_ids = set(eos) | ({pad} if pad is not None else set())

        # Capture the final-norm output at the last prompt token during prefill.
        # Kept on the GPU inside the timed region; copied to CPU after timing.
        self.feature_module, text_model = find_text_model(self.model)
        self.feature_module += ".norm"
        self._prefill_hidden = None
        text_model.norm.register_forward_hook(self._capture_prefill)

    def _capture_prefill(self, module, inputs, output):
        if self._prefill_hidden is None:
            hidden = output[0] if isinstance(output, tuple) else output
            self._prefill_hidden = hidden[0, -1].detach().clone()

    def describe(self) -> dict:
        return {
            "precision": self.precision,
            "compute_dtype": str(self.dtype),
            "quantization_config": self.qconfig.to_dict() if self.qconfig else None,
            # Non-default values only, e.g. a repetition_penalty that also applies under greedy decoding.
            "generation_config": self.model.generation_config.to_diff_dict(),
            "feature_module": self.feature_module,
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
        """Greedy answer plus timing and confidence fields.

        The returned dict's "hidden_state" entry is a float32 numpy vector meant for the
        feature store, not for the per-question JSONL row; callers should pop it.
        """
        inputs = self.processor(text=[self._prompt(question)], images=[image], return_tensors="pt")
        inputs = inputs.to(self.device)
        n_in = inputs["input_ids"].shape[1]
        self._prefill_hidden = None

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  repetition_penalty=self.repetition_penalty,
                                  return_dict_in_generate=True, output_logits=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0

        new_tokens = out.sequences[0, n_in:]
        text = self.processor.batch_decode(new_tokens[None], skip_special_tokens=True)[0].strip()
        conf = answer_confidence(torch.stack(out.logits)[:, 0, :], new_tokens, self.ignore_ids)
        if self._prefill_hidden is None:
            raise RuntimeError(f"feature hook on {self.feature_module} did not fire")
        return {
            "raw_prediction": text,
            "latency_s": latency,
            "n_input_tokens": int(n_in),
            "n_output_tokens": int(new_tokens.shape[0]),
            **conf,
            "hidden_state": self._prefill_hidden.float().cpu().numpy().astype(np.float32),
        }
