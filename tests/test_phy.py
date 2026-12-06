from __future__ import annotations

import math

import pytest
import torch

from edge6g import phy


def test_channel_shape_and_power():
    scene = phy.Scene(n_tx=2, n_rx=2, n_fft=32, n_sym=4)
    gen = torch.Generator().manual_seed(0)
    h = phy.channel(scene, 3, generator=gen)
    assert h.shape == (3, 2, 2, 4, 32, 2)
    # Normalised so mean per-element power is 1.
    power = h.pow(2).sum(dim=-1).mean().item()
    assert power == pytest.approx(1.0, rel=0.1)


def test_channel_is_frequency_correlated():
    scene = phy.Scene(n_fft=64)
    gen = torch.Generator().manual_seed(1)
    h = phy.channel(scene, 8, generator=gen)
    # Adjacent subcarriers should look more alike than distant ones.
    near = (h[..., 1, :] - h[..., 0, :]).pow(2).mean().item()
    far = (h[..., 32, :] - h[..., 0, :]).pow(2).mean().item()
    assert near < far


def test_observe_only_touches_pilots():
    scene = phy.Scene(n_fft=64, pilot_freq=4)
    gen = torch.Generator().manual_seed(0)
    h = phy.channel(scene, 2, generator=gen)
    y = phy.observe(scene, h, 10.0, generator=gen)
    assert y.shape == (2, 2, 2, 8, scene.pilots().numel(), 2)


def test_observed_snr_matches_requested():
    scene = phy.Scene(n_fft=64, n_sym=8)
    gen = torch.Generator().manual_seed(0)
    h = phy.channel(scene, 32, generator=gen)
    y = phy.observe(scene, h, 0.0, generator=gen)
    signal = h[..., scene.pilots(), :]
    noise = y - signal
    ratio = signal.pow(2).sum(-1).mean() / noise.pow(2).sum(-1).mean()
    assert ratio.item() == pytest.approx(1.0, rel=0.1)


def test_ls_restores_full_grid():
    scene = phy.Scene(n_fft=64)
    gen = torch.Generator().manual_seed(0)
    h = phy.channel(scene, 2, generator=gen)
    y = phy.observe(scene, h, 10.0, generator=gen)
    estimate = phy.ls(scene, y)
    assert estimate.shape == h.shape
    assert torch.isfinite(estimate).all()


def test_ls_is_exact_without_noise_at_pilots():
    scene = phy.Scene(n_fft=32)
    gen = torch.Generator().manual_seed(0)
    h = phy.channel(scene, 1, generator=gen)
    y = h[..., scene.pilots(), :]
    estimate = phy.ls(scene, y)
    got = estimate[..., scene.pilots(), :]
    assert torch.allclose(got, y, atol=1e-5)


def test_nmse_of_identical_signals_is_zero():
    x = torch.randn(4, 2, 8, 2)
    assert phy.nmse(x, x) == 0.0


def test_mmse_gain_is_bounded():
    assert 0.0 < phy.mmse_gain(0.0) < 1.0
    assert phy.mmse_gain(0.0) == pytest.approx(0.5)
    assert phy.mmse_gain(100.0) > 0.99


def test_neural_denoiser_preserves_shape():
    model = phy.NeuralDenoiser(width=8)
    x = torch.randn(5, 2, 32)
    assert model(x).shape == x.shape


def test_training_reduces_nmse_at_low_snr():
    scene = phy.Scene(n_fft=64, n_sym=4)
    before = phy.evaluate(scene, 0.0, batch=8, seed=0)
    model = phy.fit(scene, steps=60, batch=8, snr_db=0.0, seed=0)
    after = phy.evaluate(scene, 0.0, batch=8, seed=0, model=model)
    # The network starts near identity, so it must at least not destroy the
    # least-squares estimate, and should beat raw LS at low SNR.
    assert math.isfinite(after["neural"])
    assert after["neural"] < before["ls"]
