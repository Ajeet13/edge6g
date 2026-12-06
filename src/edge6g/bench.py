"""Measure accuracy *and* the cost of getting it.

Every row this module writes carries NMSE, milliseconds per step, and peak
device memory together, because a number without its resource cost is a
benchmark that lies.

Two things are deliberately kept out of the timed region:

- Channel generation. It is identical for every estimator, and in this
  implementation it is a sequential AR recursion, so timing it would measure
  the generator's loop overhead instead of the estimator under test.
- Data transfer. Inputs are materialised on the target device once, then the
  estimator is timed on a hot path.
"""

from __future__ import annotations

import functools
import json
import platform
import sys
import time
from pathlib import Path

import torch

from . import channel_sionna, onnx_export, phy
from . import graph as cudagraph


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, *, device: str, iters: int = 25, repeats: int = 5) -> float:
    """Median-of-repeats latency in ms.

    A single timed loop on a shared laptop is dominated by whatever else the
    machine was doing. The median over several repeats is stable under both
    transient fast windows and transient stalls; the minimum is not, because a
    brief idle moment can look like a 5x speedup that never recurs.
    """

    for _ in range(3):
        fn()
    _sync(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        _sync(device)
        samples.append((time.perf_counter() - start) / iters * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def _source(backend: str, cdl: str):
    """The channel generator for a backend, with a signature ``phy.channel`` accepts."""

    if backend == "ar":
        return phy.channel
    if backend == "sionna":
        return functools.partial(channel_sionna.channel, cdl=cdl)
    raise ValueError(f"unknown backend {backend!r}; expected 'ar' or 'sionna'")


def _inputs(
    scene: phy.Scene,
    snr: float,
    batch: int,
    device: str,
    dtype,
    seed: int,
    channel_fn=phy.channel,
):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = channel_fn(scene, batch, generator=gen, device=device, dtype=dtype)
    y = phy.observe(scene, h, snr, generator=gen)
    return y


def _forward(scene: phy.Scene, y: torch.Tensor, model):
    """The estimator pipeline: LS interpolation, then the denoiser if trained."""

    with torch.no_grad():
        estimate = phy.ls(scene, y)
        if model is not None:
            return model(phy.as_conv(estimate))
        return estimate


def sweep(
    scene: phy.Scene,
    *,
    snrs: tuple[float, ...] = (0.0, 10.0, 20.0),
    dtypes: tuple[str, ...] = ("float32",),
    devices: tuple[str, ...] = ("cpu",),
    batch: int = 8,
    eval_batch: int = 64,
    steps: int = 0,
    seed: int = 0,
    iters: int = 25,
    graph: bool = False,
    backend: str = "ar",
    cdl: str = "A",
    onnx: bool = False,
) -> list[dict]:
    source = _source(backend, cdl)
    rows: list[dict] = []
    for device in devices:
        for name in dtypes:
            dtype = phy.DTYPES[name]
            if device == "cpu" and dtype == torch.float16:
                # conv1d in fp16 is not implemented on CPU; skip rather than lie.
                continue
            for snr in snrs:
                fit_s = None
                model = None
                if steps:
                    start = time.perf_counter()
                    model = phy.fit(
                        scene,
                        steps=steps,
                        batch=batch,
                        snr_db=snr,
                        device=device,
                        dtype=dtype,
                        seed=seed,
                        channel_fn=source,
                    )
                    fit_s = round(time.perf_counter() - start, 2)

                metrics = phy.evaluate(
                    scene,
                    snr,
                    batch=eval_batch,
                    device=device,
                    dtype=dtype,
                    model=model,
                    seed=seed,
                    channel_fn=source,
                )

                y = _inputs(scene, snr, batch, device, dtype, seed, channel_fn=source)

                # Measure the inference peak, not the accuracy metric's peak:
                # computing NMSE in float64 temporarily allocates more than the
                # estimator ever does and would flatter fp16.
                baseline_mb = 0.0
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    baseline_mb = torch.cuda.memory_allocated() / 2**20
                    torch.cuda.reset_peak_memory_stats()
                _forward(scene, y, model)
                _sync(device)
                # Peak minus baseline = what this forward adds, so a channel
                # backend that happens to retain memory is not counted against
                # the estimator.
                peak = (
                    round((torch.cuda.max_memory_allocated() / 2**20) - baseline_mb, 1)
                    if device.startswith("cuda")
                    else None
                )

                ms = _time(
                    lambda y=y, model=model, device=device: _forward(scene, y, model),
                    device=device,
                    iters=iters,
                )
                ms_graph = None
                if graph and device.startswith("cuda"):
                    try:
                        ms_graph = round(
                            cudagraph.replay_latency(
                                lambda inp, model=model: _forward(scene, inp, model), y
                            ),
                            3,
                        )
                    except cudagraph.GraphUnavailable:
                        ms_graph = None

                # ONNX Runtime is the deployment path most teams actually ship,
                # so it is timed on the same input as the other two columns.
                # float32 only: an fp16 row would silently run as fp32 on the
                # CPU provider and look cheap for the wrong reason.
                ms_onnx = None
                onnx_provider = None
                if onnx and name == "float32":
                    try:
                        value, onnx_provider = onnx_export.latency(
                            scene, model, y, device=device, iters=iters
                        )
                        ms_onnx = round(value, 3)
                    except onnx_export.OnnxUnavailable as exc:
                        print(f"onnx skipped: {exc}", file=sys.stderr)

                rows.append(
                    {
                        "device": device,
                        "dtype": name,
                        "batch": batch,
                        "eval_batch": eval_batch,
                        "n_fft": scene.n_fft,
                        "snr_db": snr,
                        "backend": backend,
                        "cdl": cdl.upper() if backend == "sionna" else None,
                        "ms_step": round(ms, 3),
                        "ms_graph": ms_graph,
                        "ms_onnx": ms_onnx,
                        "onnx_provider": onnx_provider,
                        "peak_mb": peak,
                        "fit_s": fit_s,
                        **{k: round(v, 6) for k, v in metrics.items()},
                    }
                )
    return rows


def _version(module: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(module)
    except metadata.PackageNotFoundError:
        return None


def write(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tool": "edge6g",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sionna": _version("sionna"),
        "onnxruntime": _version("onnxruntime-gpu") or _version("onnxruntime"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "rows": rows,
    }
    path = out_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def plot(rows: list[dict], out_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    if not rows:
        return None
    # Prefer a GPU row for the chart: that is the configuration people care about.
    best = next((r for r in rows if r["device"].startswith("cuda")), rows[0])
    subset = [r for r in rows if r["device"] == best["device"] and r["dtype"] == best["dtype"]]
    snrs = sorted({r["snr_db"] for r in subset})
    keys = [k for k in ("ls", "mmse", "neural") if k in subset[0]]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    for key in keys:
        ys = [next(r[key] for r in subset if r["snr_db"] == snr) for snr in snrs]
        ax.semilogy(snrs, ys, marker="o", label=key.upper())
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("NMSE")
    ax.set_title(f"edge6g · {best['device']} · {best['dtype']} · FFT {best['n_fft']}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = out_dir / "nmse.png"
    fig.savefig(path)
    plt.close(fig)
    return path
