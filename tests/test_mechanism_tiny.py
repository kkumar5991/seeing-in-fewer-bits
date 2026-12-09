"""VisualTap inside real Qwen2.5-VL / Qwen3-VL generation, on tiny random-weight models (CPU).

Downloads each family's processor (tokenizer + image processor, ~10 MB) from Hugging Face, so it
only runs when FEWERBITS_TINY_VLM=1 is set.
"""

import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(os.environ.get("FEWERBITS_TINY_VLM") != "1",
                                reason="set FEWERBITS_TINY_VLM=1 (downloads processors)")

from PIL import Image  # noqa: E402

from fewerbits.mechanism import VisualTap, drift_stats, matched_noise, tree_map  # noqa: E402
from fewerbits.model import VQAModel  # noqa: E402

# use_fast=False: the fast image processor needs torch>=2.3 (Intel Macs stop at 2.2).
PIXELS = {"min_pixels": 4 * 32 * 32, "max_pixels": 16 * 32 * 32, "use_fast": False}


def _shrink(cfg, family):
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 2
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    if hasattr(t, "head_dim"):
        t.head_dim = 16
    if getattr(t, "layer_types", None):
        t.layer_types = t.layer_types[:2]
    t.rope_scaling = {**(t.rope_scaling or {}), "mrope_section": [2, 3, 3]}
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads = 2, 32, 64, 2
    v.out_hidden_size = 64
    if family == "qwen25":
        v.fullatt_block_indexes = [1]
    else:
        v.deepstack_visual_indexes = [0, 1]
        if hasattr(v, "num_position_embeddings"):
            v.num_position_embeddings = 64
    return cfg


def tiny_model(tmp_path, repo, family, seed):
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    out = tmp_path / f"{family}_{seed}"
    proc = AutoProcessor.from_pretrained(repo, **PIXELS)
    cfg = _shrink(AutoConfig.from_pretrained(repo), family)
    torch.manual_seed(seed)
    AutoModelForImageTextToText.from_config(cfg).save_pretrained(out)
    proc.save_pretrained(out)
    return str(out)


@pytest.mark.parametrize("repo,family", [("Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
                                         ("Qwen/Qwen3-VL-8B-Instruct", "qwen3")])
def test_swap_visual_tokens_between_models(tmp_path, repo, family):
    image = Image.new("RGB", (96, 64), (120, 30, 200))
    q = "What color is the image?"
    kw = dict(processor_kwargs=PIXELS, max_new_tokens=4, attn_implementation="eager")
    a = VQAModel(tiny_model(tmp_path, repo, family, 0), "16bit", **kw)
    b = VQAModel(tiny_model(tmp_path, repo, family, 1), "16bit", **kw)   # stands in for the 4-bit model
    ta, tb = VisualTap(a.model), VisualTap(b.model)

    with ta.capture():
        ra = a.answer(image, q)
    va = ta.captured
    with tb.capture():
        b.answer(image, q)
    vb = tb.captured
    if family == "qwen3":   # DeepStack levels travel with the tokens
        assert isinstance(va, tuple) and len(va[1]) == 2

    # Replacing with its own tokens changes nothing; with the other model's tokens it does.
    with ta.replace(va):
        same = a.answer(image, q)
    assert same["raw_prediction"] == ra["raw_prediction"]
    assert same["first_token_logprob"] == pytest.approx(ra["first_token_logprob"], abs=1e-5)
    with ta.replace(vb):
        swapped = a.answer(image, q)
    assert swapped["first_token_logprob"] != pytest.approx(ra["first_token_logprob"], abs=1e-5)

    # Noise of size 0 is the identity; matched noise moves tokens as far as the real swap does.
    with ta.replace(matched_noise(va, vb, 0.0, seed=1)):
        assert a.answer(image, q)["first_token_logprob"] == pytest.approx(ra["first_token_logprob"], abs=1e-5)
    noisy = matched_noise(va, vb, 1.0, seed=1)
    assert drift_stats(va, noisy)["drift_rel_main"] == pytest.approx(drift_stats(va, vb)["drift_rel_main"], rel=1e-3)
    with ta.replace(noisy):
        a.answer(image, q)
    assert ta.calls >= 1
    assert tree_map(lambda t: t.shape, va) == tree_map(lambda t: t.shape, vb)


def test_run_mechanism_end_to_end(tmp_path):
    """The run script on a tiny model (CPU, so the "low" model is 16-bit too): rows, cells, resume."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    model_dir = tiny_model(tmp_path, "Qwen/Qwen2.5-VL-7B-Instruct", "qwen25", 0)
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    Image.new("RGB", (96, 64), (10, 200, 30)).save(data / "images" / "gqa_1.png")
    recs = [{"uid": f"gqa:{i}", "dataset": "gqa", "image_id": "1", "image_path": "images/gqa_1.png",
             "question": q, "answers": ["green"], "capability": "attribute"}
            for i, q in enumerate(["What color is it?", "Is it green?"])]
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"""model: {{id: {model_dir}, attn_implementation: eager, processor_kwargs: {PIXELS}}}
quantization: {{skip_modules: null, nf4_double_quant: false}}
generation: {{prompt_suffix: "Answer briefly.", max_new_tokens: 3, repetition_penalty: 1.0}}
paths: {{data_dir: {data}, outputs_dir: {tmp_path / "out" / "main_tiny"}}}
""")
    out = tmp_path / "mech"
    cmd = [sys.executable, str(root / "scripts/exp/run_mechanism.py"), "--config", str(cfg), "--low", "16bit",
           "--out", str(out), "--noise-scales", "1", "3"]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    first = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=root)
    assert first.returncode == 0, first.stderr[-3000:]
    rows = [json.loads(l) for l in (out / "mech.jsonl").read_text().splitlines()]
    assert [r["uid"] for r in rows] == ["gqa:0", "gqa:1"]
    assert set(rows[0]["cells"]) == {"L16_V16", "L4_V4", "L16_V4", "L4_V16", "L16_N1", "L4_N1", "L16_N3", "L4_N3"}
    # Both models are the same 16-bit model here, so swapping tokens changes nothing and drift is 0.
    assert rows[0]["drift_rel_main"] == 0
    assert rows[0]["cells"]["L16_V4"]["raw_prediction"] == rows[0]["cells"]["L16_V16"]["raw_prediction"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["vision_module"].endswith("visual") and meta["n_written_this_run"] == 2
    second = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=root)
    assert second.returncode == 0 and "Complete; not loading" in second.stdout
