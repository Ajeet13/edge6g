"""Find the largest batch that actually fits, instead of guessing.

Every 6G paper assumes a datacenter accelerator. The question a student with a
laptop actually has is "what can I run before this dies?" — and the answer is a
number per card, per dtype, per scene. This module measures it.
"""

from __future__ import annotations

import torch

from . import phy


class OutOfMemory(RuntimeError):
    """Raised when a trial batch does not fit in device memory."""


def _is_oom(err: BaseException) -> bool:
    text = str(err).lower()
    return "out of memory" in text or isinstance(err, torch.cuda.OutOfMemoryError)


def _touch(scene: phy.Scene, batch: int, device: str, dtype, model) -> None:
    """One forward pass, which is where the peak allocation happens."""

    h = phy.channel(scene, batch, device=device, dtype=dtype)
    y = phy.observe(scene, h, 10.0)
    estimate = phy.ls(scene, y)
    if model is not None:
        model(phy.as_conv(estimate))


def _reset(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def probe(
    scene: phy.Scene,
    batch: int,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    model: torch.nn.Module | None = None,
) -> bool:
    """Return True if ``batch`` fits, False if it does not."""

    _reset(device)
    try:
        with torch.no_grad():
            _touch(scene, batch, device, dtype, model)
    except RuntimeError as err:
        if _is_oom(err):
            _reset(device)
            return False
        raise
    return True


def max_batch(
    scene: phy.Scene,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    model: torch.nn.Module | None = None,
    cap: int = 8192,
) -> dict:
    """Exponential search up, then bisect down to the largest fitting batch.

    Exponential-then-bisect is used rather than a fixed sweep because the
    interesting region is unknown and each trial costs real seconds on a
    laptop GPU.
    """

    if not probe(scene, 1, device=device, dtype=dtype, model=model):
        return {"max_batch": 0, "peak_mb": None, "cap_hit": False}

    good, bad = 1, None
    while good * 2 <= cap:
        trial = good * 2
        if probe(scene, trial, device=device, dtype=dtype, model=model):
            good = trial
        else:
            bad = trial
            break

    if bad is not None:
        while bad - good > 1:
            mid = (good + bad) // 2
            if probe(scene, mid, device=device, dtype=dtype, model=model):
                good = mid
            else:
                bad = mid

    # Re-run the winner so peak memory reflects the batch we report.
    _reset(device)
    with torch.no_grad():
        _touch(scene, good, device, dtype, model)

    return {
        "max_batch": good,
        "peak_mb": _peak_mb(device),
        "cap_hit": good >= cap,
    }


def fit_report(
    scene: phy.Scene,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    model: torch.nn.Module | None = None,
    budget_mb: float | None = None,
    cap: int = 8192,
) -> dict:
    """Largest batch plus how much of a stated memory budget it consumes."""

    result = max_batch(scene, device=device, dtype=dtype, model=model, cap=cap)
    peak = result["peak_mb"]
    headroom = None
    if peak is not None and budget_mb:
        headroom = round(100.0 * (1.0 - peak / budget_mb), 1)
    return {
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "n_fft": scene.n_fft,
        "n_tx": scene.n_tx,
        "n_rx": scene.n_rx,
        **result,
        "budget_mb": budget_mb,
        "headroom_pct": headroom,
    }
