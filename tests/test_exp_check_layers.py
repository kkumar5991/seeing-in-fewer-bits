import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

from check_quantized_layers import check  # noqa: E402


def _meta(tmp_path, counts):
    p = tmp_path / "nf4.meta.json"
    p.write_text(json.dumps({"model": {"linear_counts": counts}}))
    return p


def test_check_detects_which_component_was_quantized(tmp_path):
    vision16 = _meta(tmp_path, {"vision": {"Linear": 116}, "language": {"Linear4bit": 252}, "lm_head": {"Linear": 1}})
    assert check(f"{vision16}:vision=16bit,language=4bit")[0] == "ok"
    # A skip_modules name that matched nothing leaves everything quantized: must be flagged.
    assert check(f"{vision16}:vision=4bit,language=16bit")[0] == "WRONG"
    assert check(f"{tmp_path / 'absent.json'}:vision=4bit")[0] == "missing"
