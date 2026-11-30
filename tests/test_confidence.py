import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from fewerbits.model import answer_confidence  # noqa: E402

EOS = 9


def logits_for(probs_per_step):
    """Logits whose softmax is exactly the given probabilities (vocab of 10)."""
    rows = []
    for probs in probs_per_step:
        p = torch.full((10,), 1e-12)
        for tok, val in probs.items():
            p[tok] = val
        rows.append((p / p.sum()).log())
    return torch.stack(rows)


def test_answer_stats_exclude_eos():
    logits = logits_for([{3: 0.8, 4: 0.2}, {5: 0.5, 6: 0.5}, {EOS: 1.0}])
    c = answer_confidence(logits, torch.tensor([3, 5, EOS]), ignore_ids={EOS})
    assert c["logprob_mean"] == pytest.approx((math.log(0.8) + math.log(0.5)) / 2, abs=1e-5)
    assert c["logprob_min"] == pytest.approx(math.log(0.5), abs=1e-5)
    assert c["logprob_sum"] == pytest.approx(math.log(0.4), abs=1e-5)
    assert c["first_token_logprob"] == pytest.approx(math.log(0.8), abs=1e-5)
    assert c["first_token_margin"] == pytest.approx(0.6, abs=1e-5)
    expected_entropy = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    assert c["first_token_entropy"] == pytest.approx(expected_entropy, abs=1e-4)


def test_empty_answer_gives_none_not_nan():
    c = answer_confidence(logits_for([{EOS: 0.9, 2: 0.1}]), torch.tensor([EOS]), ignore_ids={EOS})
    assert c["logprob_mean"] is None and c["logprob_min"] is None
    assert c["first_token_logprob"] == pytest.approx(math.log(0.9), abs=1e-5)


def test_bf16_logits_accepted():
    logits = logits_for([{1: 0.7, 2: 0.3}]).to(torch.bfloat16)
    c = answer_confidence(logits, torch.tensor([1]), ignore_ids=[])
    assert c["logprob_mean"] == pytest.approx(math.log(0.7), abs=2e-2)
