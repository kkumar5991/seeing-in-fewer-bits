import pytest

from fewerbits.config import get, load_config


def test_base_merge(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "model: {id: a, processor_kwargs: {min_pixels: 1, max_pixels: 2}, attn: sdpa}\n"
        "paths: {data_dir: d, outputs_dir: o}\n")
    (tmp_path / "child.yaml").write_text(
        "base: base.yaml\nmodel: {id: b, processor_kwargs: {max_pixels: 3}}\npaths: {outputs_dir: o2}\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg == {"model": {"id": "b", "processor_kwargs": {"min_pixels": 1, "max_pixels": 3}, "attn": "sdpa"},
                   "paths": {"data_dir": "d", "outputs_dir": "o2"}}
    assert get(cfg, "paths.outputs_dir") == "o2"


def test_cycle(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "a.yaml")


def test_repo_configs():
    base, q3 = load_config("configs/pilot.yaml"), load_config("configs/pilot_qwen3vl8b.yaml")
    assert q3["model"]["id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert q3["paths"]["data_dir"] == base["paths"]["data_dir"]          # same questions
    assert q3["paths"]["outputs_dir"] != base["paths"]["outputs_dir"]    # separate results
    assert q3["generation"] == base["generation"] and q3["data"] == base["data"]
