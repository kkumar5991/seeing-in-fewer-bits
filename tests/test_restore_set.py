import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import restore_set  # noqa: E402


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


IMAGES = {("vqav2", "1"): _png("red"), ("gqa", "g7"): _png("blue")}


def _fake_sources(monkeypatch):
    # load_candidates gives every question in the split with its parquet location; fetch_images
    # fills the original bytes. Stand-ins keyed the same way as the real ones.
    def load_candidates(name, cfg):
        return [{"uid": "vqav2:10", "image_id": "1", "_file": "f.parquet", "_row": 3},
                {"uid": "vqav2:99", "image_id": "2", "_file": "f.parquet", "_row": 4}]

    def fetch_images(name, cfg, recs):
        for r in recs:
            assert name == "gqa" or (r["_file"], r["_row"]) == ("f.parquet", 3)
            r["_image_bytes"] = IMAGES[(name, r["image_id"])]

    monkeypatch.setattr(restore_set, "load_candidates", load_candidates)
    monkeypatch.setattr(restore_set, "fetch_images", fetch_images)


def test_restore_writes_the_manifest_images(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    records = [{"uid": "vqav2:10", "dataset": "vqav2", "image_id": "1", "image_path": "images/vqav2_1.png"},
               {"uid": "gqa:5", "dataset": "gqa", "image_id": "g7", "image_path": "images/gqa_g7.png"}]
    image_dir = tmp_path / "images"
    assert restore_set.restore(records, {"vqav2": {}, "gqa": {}}, image_dir) == 2
    assert (image_dir / "vqav2_1.png").read_bytes() == IMAGES[("vqav2", "1")]
    assert (image_dir / "gqa_g7.png").exists()
    # Second call: everything is on disk, nothing fetched.
    assert restore_set.restore(records, {"vqav2": {}, "gqa": {}}, image_dir) == 0


def test_restore_refuses_unknown_questions_and_mismatched_files(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    unknown = [{"uid": "vqav2:404", "dataset": "vqav2", "image_id": "1", "image_path": "images/vqav2_1.png"}]
    with pytest.raises(SystemExit, match="not in the source data"):
        restore_set.restore(unknown, {"vqav2": {}}, tmp_path / "images")
    wrong_ext = [{"uid": "vqav2:10", "dataset": "vqav2", "image_id": "1", "image_path": "images/vqav2_1.jpg"}]
    with pytest.raises(SystemExit, match="different bytes"):
        restore_set.restore(wrong_ext, {"vqav2": {}}, tmp_path / "images2")


def test_fingerprint_matches_extraexperiments_check():
    recs = [{"uid": "b", "fold": "test"}, {"uid": "a", "fold": "train"}]
    import hashlib
    assert restore_set.fingerprint(recs) == hashlib.sha256(b"a\ttrain\nb\ttest").hexdigest()
