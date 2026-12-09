import pytest

torch = pytest.importorskip("torch")

from fewerbits.mechanism import (VisualTap, drift_stats, find_vision_module, matched_noise,  # noqa: E402
                                 seed_for, tree_map)


class ToyVision(torch.nn.Module):
    """Returns (tokens, [deepstack level]) like Qwen3-VL's vision module."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 6)

    def forward(self, x):
        y = self.proj(x)
        return y, [2 * y]


class ToyVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = ToyVision()
        self.model.visual.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.head = torch.nn.Linear(6, 1)

    def forward(self, x):
        tokens, deep = self.model.visual(x)
        return self.head(tokens + deep[0]).sum()


def test_find_vision_module_picks_top_level():
    name, _ = find_vision_module(ToyVLM())
    assert name == "model.visual"


def test_drift_and_matched_noise():
    torch.manual_seed(0)
    ref = (torch.randn(5, 6), [torch.randn(5, 6)])
    other = tree_map(lambda t: t + 0.1 * torch.randn_like(t), ref)
    d = drift_stats(ref, other)
    assert {"drift_rel_main", "drift_cos_main", "drift_rel_deepstack1", "drift_rel_deepstack"} <= set(d)
    assert d["n_visual_tokens"] == 5 and 0 < d["drift_rel_main"] < 1 and d["drift_cos_main"] > 0.9
    assert drift_stats(ref, ref)["drift_rel_main"] == 0

    noisy = matched_noise(ref, other, scale=1.0, seed=seed_for("q1"))
    # Same per-token error size as the real error, different direction.
    real = (other[0] - ref[0]).norm(dim=1)
    fake = (noisy[0] - ref[0]).norm(dim=1)
    assert torch.allclose(real, fake, rtol=1e-4)
    assert not torch.allclose(noisy[0], other[0])
    assert torch.allclose(matched_noise(ref, other, 3.0, 7)[1][0].sub(ref[1][0]).norm(dim=1),
                          3 * (other[1][0] - ref[1][0]).norm(dim=1), rtol=1e-4)
    assert torch.equal(matched_noise(ref, other, 1.0, 7)[0], matched_noise(ref, other, 1.0, 7)[0])
    assert torch.allclose(matched_noise(ref, other, 0.0, 7)[0], ref[0])


def test_tap_capture_and_replace():
    m, x = ToyVLM(), torch.randn(3, 4)
    tap = VisualTap(m)
    base = m(x)
    with tap.capture():
        assert torch.equal(m(x), base)          # capturing doesn't change the output
    captured = tap.captured
    assert isinstance(captured, tuple) and len(captured[1]) == 1
    with tap.replace(captured):
        assert torch.allclose(m(x), base)        # replacing with its own output: identical
    zeros = tree_map(torch.zeros_like, captured)
    with tap.replace(zeros):
        assert torch.allclose(m(x), m.head.bias * 3)
    assert torch.equal(m(x), base)               # hook inactive outside the block
    with pytest.raises(ValueError, match="shape"):
        with tap.replace((torch.zeros(2, 6), [torch.zeros(2, 6)])):
            m(x)
    with pytest.raises(RuntimeError, match="never fired"):
        with tap.capture():
            pass
