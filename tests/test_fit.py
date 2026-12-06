from __future__ import annotations

import pytest
import torch

from edge6g import fit, phy


def test_probe_reports_true_for_trivial_batch():
    scene = phy.Scene(n_fft=16, n_sym=2)
    assert fit.probe(scene, 1, device="cpu") is True


def test_max_batch_respects_cap():
    scene = phy.Scene(n_fft=16, n_sym=2)
    result = fit.max_batch(scene, device="cpu", cap=4)
    assert result["max_batch"] == 4
    assert result["cap_hit"] is True
    assert result["peak_mb"] is None


def test_fit_report_shape():
    scene = phy.Scene(n_fft=16, n_sym=2)
    report = fit.fit_report(scene, device="cpu", dtype=torch.float32, budget_mb=6144)
    for key in ("device", "dtype", "max_batch", "peak_mb", "headroom_pct"):
        assert key in report
    assert report["dtype"] == "float32"


def test_fit_linear_recovers_known_slope():
    pairs = [(1, 100), (2, 150), (4, 250), (8, 450)]
    intercept, slope, residual = fit.fit_linear(pairs)
    assert intercept == pytest.approx(50.0)
    assert slope == pytest.approx(50.0)
    assert residual == pytest.approx(0.0)


def test_fit_linear_reports_residual():
    pairs = [(1, 100), (2, 160), (4, 240)]
    _, _, residual = fit.fit_linear(pairs)
    assert residual > 0


def test_recommend_batch_rounds_down_to_power_of_two():
    pairs = [(1, 10 * 2**20), (2, 20 * 2**20), (4, 40 * 2**20)]
    batch, residual = fit.recommend_batch(pairs, budget_mb=100)
    assert batch == 8
    assert residual == pytest.approx(0.0)


def test_recommend_batch_returns_zero_when_budget_too_small():
    pairs = [(1, 10 * 2**20), (2, 20 * 2**20), (4, 40 * 2**20)]
    batch, _ = fit.recommend_batch(pairs, budget_mb=5)
    assert batch == 0


def test_recommend_batch_refuses_single_probe():
    with pytest.raises(ValueError, match="fewer than two"):
        fit.recommend_batch([(4, 40 * 2**20)], budget_mb=100)


def test_recommend_batch_flat_memory_returns_largest_probe():
    pairs = [(1, 10 * 2**20), (2, 10 * 2**20), (4, 10 * 2**20)]
    batch, _ = fit.recommend_batch(pairs, budget_mb=100)
    assert batch == 4


def test_fit_report_recommend_refuses_without_probes():
    scene = phy.Scene(n_fft=16, n_sym=2)
    with pytest.raises(ValueError, match="fewer than two"):
        fit.fit_report(scene, device="cpu", budget_mb=500, recommend=True)


def test_fit_report_unchanged_without_recommend():
    scene = phy.Scene(n_fft=16, n_sym=2)
    report = fit.fit_report(scene, device="cpu", budget_mb=6144)
    assert "recommended_batch" not in report
    assert "fit_residual_mb" not in report
    assert "probes" not in report
