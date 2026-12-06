from __future__ import annotations

import pytest
import torch

from edge6g import bench, phy


def test_source_rejects_unknown_backend():
    with pytest.raises(ValueError):
        bench._source("nope", "A")


def test_source_returns_ar_channel_by_default():
    assert bench._source("ar", "A") is phy.channel


def test_sionna_backend_is_a_partial_of_the_adapter():
    from edge6g import channel_sionna

    source = bench._source("sionna", "C")
    assert source.func is channel_sionna.channel
    assert source.keywords["cdl"] == "C"


def test_sionna_channel_shape_power_and_seed():
    pytest.importorskip("sionna")
    from edge6g import channel_sionna

    scene = phy.Scene(n_fft=16, n_sym=2)
    h = channel_sionna.channel(scene, 2, cdl="A")
    assert h.shape == (2, 2, 2, 2, 16, 2)
    assert torch.isfinite(h).all()
    # Unit average power, so `observe` can calibrate noise to the requested SNR.
    assert abs(float(h.pow(2).sum(dim=-1).mean()) - 1.0) < 1e-3

    def draw():
        gen = torch.Generator()
        gen.manual_seed(11)
        return channel_sionna.channel(scene, 2, cdl="A", generator=gen)

    assert torch.equal(draw(), draw())
