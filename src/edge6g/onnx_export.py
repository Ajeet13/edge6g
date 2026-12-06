"""Optional ONNX Runtime backend for the estimator forward pass.

The point of this module is a third latency column: eager PyTorch, a CUDA graph,
and ONNX Runtime, for the same estimator on the same input. ONNX Runtime is the
path most teams actually deploy, so a table that stops at PyTorch is incomplete.

Nothing here is imported unless ``--onnx`` is passed: ``onnxruntime`` is an
optional extra, and a missing install must not break the core tool.
"""

from __future__ import annotations

import copy
import os
import tempfile
import time
import warnings
from pathlib import Path

import torch

from . import phy

_INSTALL = 'pip install -e ".[onnx]"'


class OnnxUnavailable(RuntimeError):
    """Raised when ONNX export or ONNX Runtime cannot be used."""


class Estimator(torch.nn.Module):
    """LS interpolation plus the optional denoiser, as one exportable graph."""

    def __init__(self, scene: phy.Scene, model: torch.nn.Module | None) -> None:
        super().__init__()
        self.scene = scene
        self.model = model

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        estimate = phy.ls(self.scene, y)
        if self.model is not None:
            return self.model(phy.as_conv(estimate))
        return estimate


def _import():
    # ONNX Runtime's CUDA provider dlopens cuBLAS/cuDNN by name. A torch cu12
    # wheel already ships compatible ones beside torch, so add that directory
    # instead of asking every user to edit PATH. Best effort: on failure ORT
    # falls back to the CPU provider and the row says so.
    if os.name == "nt":
        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            try:
                os.add_dll_directory(str(lib))
            except OSError:
                pass
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OnnxUnavailable(f"onnxruntime is not installed. Install it with: {_INSTALL}") from exc
    return ort


def _providers(device: str) -> list[str]:
    if device.startswith("cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def export(
    scene: phy.Scene,
    model: torch.nn.Module | None,
    y: torch.Tensor,
    path: Path,
) -> Path:
    """Export the estimator to ``path`` with a dynamic batch axis.

    Tracing happens on CPU on a copy of the model. The graph itself is
    device-agnostic, so ONNX Runtime still executes it on the requested
    provider; tracing on the accelerator only invites mixed-device errors from
    constant folding.
    """

    _import()
    clone = copy.deepcopy(model) if model is not None else None
    module = Estimator(scene, clone).eval().cpu()
    example = y[:1].detach().to(device="cpu", dtype=torch.float32).clone()
    try:
        with warnings.catch_warnings():
            # The estimator's shape validation compares a Python int to a traced
            # shape, which is a TracerWarning even though it cannot change the
            # graph. Suppressing it keeps `--onnx` readable.
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                module,
                (example,),
                str(path),
                input_names=["y"],
                output_names=["estimate"],
                dynamic_axes={"y": {0: "batch"}, "estimate": {0: "batch"}},
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
    except Exception as exc:  # export failures are runtime-dependent
        raise OnnxUnavailable(f"ONNX export failed: {exc}") from exc
    return path


def latency(
    scene: phy.Scene,
    model: torch.nn.Module | None,
    y: torch.Tensor,
    *,
    device: str,
    iters: int = 25,
    repeats: int = 5,
) -> tuple[float, str]:
    """Median latency in ms and the provider actually used.

    Only float32 is exported: ONNX Runtime on this machine has no fp16 kernel
    without the GPU build, and silently running fp16 as fp32 would produce a row
    that looks cheap for the wrong reason.
    """

    if y.dtype != torch.float32:
        raise OnnxUnavailable("ONNX export is float32 only on this build")

    ort = _import()
    with tempfile.TemporaryDirectory() as tmp:
        path = export(scene, model, y, Path(tmp) / "estimator.onnx")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Warnings about inserted Memcpy nodes are expected: the input comes from
        # the host. Surfacing them on every row would drown the table.
        options.log_severity_level = 3
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=_providers(device)
        )
        provider = session.get_providers()[0]
        feed = {"y": y.detach().cpu().numpy()}

        for _ in range(5):
            session.run(None, feed)

        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            for _ in range(iters):
                session.run(None, feed)
            samples.append((time.perf_counter() - start) / iters * 1000.0)
        samples.sort()
        return samples[len(samples) // 2], provider
