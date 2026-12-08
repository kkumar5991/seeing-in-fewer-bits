"""Check which components a run actually quantized, from its <precision>.meta.json `linear_counts`.

The component switches (`quantization.skip_modules: [visual]` / `[language_model]`) depend on module
names; a name that matches nothing silently quantizes everything. This catches that.

  python scripts/exp/check_quantized_layers.py                      # the headline runs (defaults)
  python scripts/exp/check_quantized_layers.py --expect outputs/x/nf4.meta.json:vision=16bit,language=4bit

Exit code 1 if a meta file contradicts its expectation; missing files are reported and skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULTS = [
    f"outputs/exp_visiononly4_{m}/nf4.meta.json:vision=4bit,language=16bit" for m in ("qwen3vl8b", "qwen25vl7b")
] + [
    f"outputs/exp_{d}_{m}/nf4.meta.json:vision=16bit,language=4bit"
    for d in ("vision16", "cv_vision16") for m in ("qwen3vl8b", "qwen25vl7b")
]


def quantized(counts: dict) -> bool:
    """True if any linear layer of the component is a bitsandbytes 4/8-bit layer."""
    return any(("4bit" in k or "8bit" in k) and n for k, n in counts.items())


def check(spec: str) -> tuple[str, str]:
    path, _, wanted = spec.rpartition(":")
    meta = Path(path)
    if not meta.exists():
        return "missing", f"{path}: not found (run not finished?)"
    counts = json.loads(meta.read_text())["model"]["linear_counts"]
    problems, seen = [], []
    for item in wanted.split(","):
        comp, want = item.split("=")
        got = "4bit" if quantized(counts.get(comp, {})) else "16bit"
        seen.append(f"{comp}={got} {counts.get(comp)}")
        if got != want:
            problems.append(f"{comp} is {got}, expected {want}")
    status = "WRONG" if problems else "ok"
    return status, f"{path}: {'; '.join(problems) if problems else ', '.join(seen)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--expect", action="append", default=None, metavar="META:comp=4bit|16bit,...")
    args = parser.parse_args()
    results = [check(s) for s in (args.expect or DEFAULTS)]
    for status, msg in results:
        print(f"[{status:7s}] {msg}")
    if any(status == "WRONG" for status, _ in results):
        print("Some runs did not quantize the intended components: don't use their results.")
        sys.exit(1)


if __name__ == "__main__":
    main()
