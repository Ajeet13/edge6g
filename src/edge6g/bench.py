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

import json
import platform
import sys
import time
from pathlib import Path

import torch

from . import graph as cudagraph
from . import phy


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


def _peak_mb(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def _inputs(scene: phy.Scene, snr: float, batch: int, device: str, dtype, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = phy.channel(scene, batch, generator=gen, device=device, dtype=dtype)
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
) -> list[dict]:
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
                )

                y = _inputs(scene, snr, batch, device, dtype, seed)

                # Measure the inference peak, not the accuracy metric's peak:
                # computing NMSE in float64 temporarily allocates more than the
                # estimator ever does and would flatter fp16.
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                _forward(scene, y, model)
                _sync(device)
                peak = _peak_mb(device)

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
                rows.append(
                    {
                        "device": device,
                        "dtype": name,
                        "batch": batch,
                        "eval_batch": eval_batch,
                        "n_fft": scene.n_fft,
                        "snr_db": snr,
                        "ms_step": round(ms, 3),
                        "ms_graph": ms_graph,
                        "peak_mb": peak,
                        "fit_s": fit_s,
                        **{k: round(v, 6) for k, v in metrics.items()},
                    }
                )
    return rows


def write(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tool": "edge6g",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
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
