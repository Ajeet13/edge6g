from __future__ import annotations

import pytest
import torch

from edge6g import onnx_export, phy

SCENE = phy.Scene(n_fft=16, n_sym=2)


def _pilots(batch: int = 1) -> torch.Tensor:
    """Observations at pilot positions only, which is what ``phy.ls`` consumes."""

    n_p = len(SCENE.pilots("cpu"))
    return torch.randn(batch, 2, n_p, 2)


def test_estimator_matches_the_reference_pipeline_without_a_denoiser():
    y = _pilots(3)
    out = onnx_export.Estimator(SCENE, None)(y)
    assert torch.allclose(out, phy.ls(SCENE, y))


def test_fp16_is_rejected_before_any_export_work():
    y = _pilots().to(torch.float16)
    with pytest.raises(onnx_export.OnnxUnavailable):
        onnx_export.latency(SCENE, None, y, device="cpu")


def test_export_roundtrip_matches_eager():
    pytest.importorskip("onnxruntime")
    import tempfile
    from pathlib import Path

    y = _pilots(4)
    with tempfile.TemporaryDirectory() as tmp:
        path = onnx_export.export(SCENE, None, y, Path(tmp) / "m.onnx")
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = session.run(None, {"y": y.numpy()})[0]
    assert got.shape == tuple(phy.ls(SCENE, y).shape)
    assert abs(float(got.mean()) - float(phy.ls(SCENE, y).mean())) < 1e-4
