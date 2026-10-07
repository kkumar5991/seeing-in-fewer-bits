import pytest

from fewerbits.scoring import clean_prediction, exact_match, normalize_answer, score, vqa_accuracy


@pytest.mark.parametrize("raw, expected", [
    ("Yes.", "yes"),
    ("  Two  ", "2"),
    ("the red car", "red car"),
    ("dont know", "don't know"),
    ("1,000", "1000"),
    ("3.5", "3.5"),
    ("left-hand side", "left hand side"),
])
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_vqa_accuracy_consensus():
    gts = ["2"] * 3 + ["3"] * 7
    # Each leave-one-out subset with a "2" removed has 2 matches -> 2/3; otherwise 3 -> 1.
    assert vqa_accuracy("two", gts) == pytest.approx((3 * (2 / 3) + 7 * 1.0) / 10)
    assert vqa_accuracy("3", gts) == pytest.approx(1.0)
    assert vqa_accuracy("4", gts) == 0.0


def test_vqa_accuracy_single_annotator_match():
    gts = ["cat"] + ["dog"] * 9
    assert vqa_accuracy("cat", gts) == pytest.approx(9 * (1 / 3) / 10)


def test_exact_match():
    assert exact_match("Yes.", "yes") == 1.0
    assert exact_match("the table", "table") == 1.0
    assert exact_match("chair", "table") == 0.0


def test_clean_prediction_keeps_first_line():
    assert clean_prediction("\n  Blue\nBecause the sky...") == "Blue"
    assert clean_prediction("") == ""


def test_score_dispatch():
    assert score("gqa", "Left", ["left"]) == 1.0
    assert score("textvqa", "STOP", ["stop"] * 10) == 1.0
    with pytest.raises(KeyError):
        score("unknown", "x", ["x"])
