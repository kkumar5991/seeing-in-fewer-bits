"""How vision-quantization error reaches the language model (experiment 1 on exp/compounding).

The vision module's output is what the language model sees of the image: the visual tokens (for
Qwen3-VL also the DeepStack features injected into early decoder layers). `VisualTap` hooks that
output to capture it, or to replace it with another model's or a perturbed version, so a 16-bit and
a 4-bit model loaded side by side can exchange visual tokens:

    language model 16-bit + visual tokens from the 4-bit vision tower, and vice versa
    either language model + 16-bit tokens plus random noise as large as the real quantization error

The visual features are computed once per answer (in the prefill), so one hook covers generation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import contextmanager

import torch

VISION_MODULE_NAMES = ("visual", "vision_tower", "vision_model")


def find_vision_module(model: torch.nn.Module) -> tuple[str, torch.nn.Module]:
    """The top-level vision module (Qwen: `visual`; LLaVA / Gemma: `vision_tower`; InternVL: `vision_model`)."""
    found = [(n, m) for n, m in model.named_modules() if n.split(".")[-1] in VISION_MODULE_NAMES]
    if not found:
        raise RuntimeError(f"no module named one of {VISION_MODULE_NAMES} in this model")
    return min(found, key=lambda nm: nm[0].count("."))


def tree_map(fn: Callable, *trees):
    """Apply fn to matching tensors of nested tuples/lists (other leaves are taken from the first tree)."""
    first = trees[0]
    if isinstance(first, torch.Tensor):
        return fn(*trees)
    if isinstance(first, (tuple, list)):
        if any(len(t) != len(first) for t in trees):
            raise ValueError("visual outputs have different structures")
        out = [tree_map(fn, *parts) for parts in zip(*trees)]
        return type(first)(out) if isinstance(first, tuple) else out
    return first


def tree_tensors(tree) -> list[torch.Tensor]:
    if isinstance(tree, torch.Tensor):
        return [tree]
    if isinstance(tree, (tuple, list)):
        return [t for part in tree for t in tree_tensors(part)]
    return []


def _rows(t: torch.Tensor) -> torch.Tensor:
    return t.float().reshape(-1, t.shape[-1])


def drift_stats(ref, other) -> dict:
    """How far `other` (4-bit vision) moved the visual tokens away from `ref` (16-bit vision).

    main = the visual tokens placed in the prompt; deepstack = Qwen3-VL's extra feature levels (mean).
    rel = per-token ||other - ref|| / ||ref||, averaged over tokens; cos = per-token cosine similarity.
    """
    out = {}
    pairs = list(zip(tree_tensors(ref), tree_tensors(other)))
    for i, (r, o) in enumerate(pairs):
        r, o = _rows(r), _rows(o)
        if r.shape != o.shape:
            raise ValueError(f"visual output {i}: shapes differ {tuple(r.shape)} vs {tuple(o.shape)}")
        rel = ((o - r).norm(dim=1) / r.norm(dim=1).clamp_min(1e-8)).mean().item()
        cos = torch.nn.functional.cosine_similarity(o, r, dim=1).mean().item()
        key = "main" if i == 0 else f"deepstack{i}"
        out[f"drift_rel_{key}"], out[f"drift_cos_{key}"] = rel, cos
    deep = [v for k, v in out.items() if k.startswith("drift_rel_deepstack")]
    if deep:
        out["drift_rel_deepstack"] = sum(deep) / len(deep)
    out["n_visual_tokens"] = int(_rows(tree_tensors(ref)[0]).shape[0])
    return out


def seed_for(uid: str, salt: int = 0) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{uid}".encode()).digest()[:8], "little") & (2**63 - 1)


def matched_noise(ref, other, scale: float, seed: int):
    """ref plus random noise whose per-token norm equals `scale` x the real error ||other - ref||.

    Same size as the quantization error token by token, but a random direction: comparing the two
    separates "how much the tokens moved" from "which way".
    """
    gen = torch.Generator().manual_seed(seed)

    def perturb(r, o):
        rr, oo = _rows(r), _rows(o)
        noise = torch.randn(rr.shape, generator=gen).to(rr.device)
        noise = noise / noise.norm(dim=1, keepdim=True).clamp_min(1e-8)
        noise = noise * (oo - rr).norm(dim=1, keepdim=True) * scale
        return (rr + noise).reshape(r.shape).to(r.dtype)

    return tree_map(perturb, ref, other)


class VisualTap:
    """Forward hook on a model's vision module: capture its output, or replace it."""

    def __init__(self, model: torch.nn.Module):
        self.name, module = find_vision_module(model)
        self._mode, self._replacement, self.captured, self.calls = None, None, None, 0
        module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self._mode is None:
            return None
        self.calls += 1
        if self._mode == "capture":
            self.captured = tree_map(lambda t: t.detach().clone(), output)
            return None

        def swap(o, r):
            if o.shape != r.shape:
                raise ValueError(f"replacement shape {tuple(r.shape)} != visual output {tuple(o.shape)}")
            return r.to(device=o.device, dtype=o.dtype)

        return tree_map(swap, output, self._replacement)

    @contextmanager
    def _active(self, mode, replacement=None):
        self._mode, self._replacement, self.calls = mode, replacement, 0
        try:
            yield self
        finally:
            self._mode, self._replacement = None, None
        if self.calls == 0:
            raise RuntimeError(f"the hook on {self.name} never fired: no visual features were computed")

    def capture(self):
        """Within the block, record the vision module's output in `self.captured`."""
        return self._active("capture")

    def replace(self, replacement):
        """Within the block, the language model receives `replacement` instead of the vision output."""
        return self._active("replace", replacement)
