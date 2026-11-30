import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fewerbits.features import load_features, write_shard


def test_shards_roundtrip_and_later_shard_wins(tmp_path):
    d = tmp_path / "features" / "nf4"
    write_shard(d, ["a", "b"], [np.zeros(4), np.ones(4)])
    write_shard(d, ["b", "c"], [np.full(4, 2.0), np.full(4, 3.0)])  # "b" re-run after resume

    uids, feats = load_features(tmp_path, "nf4")
    assert uids == ["a", "b", "c"]
    assert feats.dtype == np.float32 and feats.shape == (3, 4)
    np.testing.assert_array_equal(feats[1], np.full(4, 2.0))
    assert not list(d.glob(".tmp*")), "temp file left behind"


def test_load_in_given_order_and_missing_raises(tmp_path):
    write_shard(tmp_path / "features" / "16bit", ["a", "b"], [np.zeros(2), np.ones(2)])
    uids, feats = load_features(tmp_path, "16bit", uids=["b", "a"])
    np.testing.assert_array_equal(feats[:, 0], [1.0, 0.0])
    with pytest.raises(KeyError):
        load_features(tmp_path, "16bit", uids=["a", "zzz"])


def test_resume_drops_truncated_line(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from run_inference import load_done

    path = tmp_path / "nf4.jsonl"
    path.write_text(json.dumps({"uid": "a"}) + "\n" + '{"uid": "b", "raw_pre')
    assert load_done(path) == {"a"}
    assert path.read_text() == json.dumps({"uid": "a"}) + "\n"
    sys.modules.pop("run_inference", None)
