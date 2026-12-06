from __future__ import annotations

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
