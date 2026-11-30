from collections import Counter

from fewerbits.sampling import assign_folds, pick_stratified


def _cands(n_images=200, per_image=4):
    caps = ["a", "b", "c", "d"]
    return [{"uid": f"q{i}_{j}", "image_id": f"img{i}", "capability": caps[(i + j) % 4],
             "question": f"question {j}?"} for i in range(n_images) for j in range(per_image)]


def test_quotas_caps_and_exclusion():
    cands = _cands()
    exclude = {c["uid"] for c in cands[:40]}
    picked, short = pick_stratified(cands, {"a": 30, "b": 20, "c": 10}, seed=0, max_per_image=1,
                                    exclude_uids=exclude)
    chosen = [cands[i] for i in picked]
    assert short == {}
    assert Counter(c["capability"] for c in chosen) == {"a": 30, "b": 20, "c": 10}   # no "d": no quota
    assert max(Counter(c["image_id"] for c in chosen).values()) == 1
    assert not exclude & {c["uid"] for c in chosen}


def test_deterministic_and_shortfall():
    cands = _cands(n_images=10)
    p1, s1 = pick_stratified(cands, {"a": 100}, seed=3, max_per_image=2)
    p2, _ = pick_stratified(cands, {"a": 100}, seed=3, max_per_image=2)
    assert p1 == p2 and s1 == {"a": 100 - len(p1)}
    assert pick_stratified(cands, {"a": 5}, seed=4)[0] != pick_stratified(cands, {"a": 5}, seed=5)[0]


def test_duplicate_question_on_same_image_skipped():
    cands = [{"uid": "1", "image_id": "x", "capability": "a", "question": "What color?"},
             {"uid": "2", "image_id": "x", "capability": "a", "question": "what color"},
             {"uid": "3", "image_id": "y", "capability": "a", "question": "What color?"}]
    picked, _ = pick_stratified(cands, {"a": 3}, seed=0)
    assert sorted(cands[i]["uid"] for i in picked) in (["1", "3"], ["2", "3"])


def test_folds_grouped_by_image_and_balanced():
    recs = [{**c, "dataset": ds} for ds in ("gqa", "vqav2") for c in _cands(n_images=150, per_image=3)]
    for r in recs:
        r["uid"] = f"{r['dataset']}:{r['uid']}"
    folds = assign_folds(recs, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    assert set(folds) == {r["uid"] for r in recs}
    by_image = {}
    for r in recs:
        by_image.setdefault((r["dataset"], r["image_id"]), set()).add(folds[r["uid"]])
    assert all(len(f) == 1 for f in by_image.values())
    for ds in ("gqa", "vqav2"):
        n = Counter(folds[r["uid"]] for r in recs if r["dataset"] == ds)
        assert abs(n["train"] / 450 - 0.6) < 0.02 and abs(n["test"] / 450 - 0.2) < 0.02
    assert folds == assign_folds(recs, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
