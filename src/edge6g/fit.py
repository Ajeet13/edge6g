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


def _peak_bytes(device: str) -> int | None:
    """Peak bytes allocated by the last trial, or None off CUDA."""
    if not device.startswith("cuda"):
        return None
    return int(torch.cuda.max_memory_allocated())


def _round_down_pow2(n: int) -> int:
    """Largest power of two no greater than ``n`` (0 when ``n`` < 1)."""
    if n < 1:
        return 0
    return 1 << (n.bit_length() - 1)


def fit_linear(pairs) -> tuple[float, float, float]:
    """Least-squares fit ``peak ≈ intercept + slope * batch`` over probes.

    ``pairs`` is a sequence of ``(batch, peak_bytes)`` from successful
    probes. Returns ``(intercept_bytes, slope_bytes_per_batch,
    max_residual_bytes)``. Raises ValueError with fewer than two probes —
    a line cannot be fitted from a single point.
    """

    points = [(int(batch), float(peak)) for batch, peak in pairs]
    if len(points) < 2:
        raise ValueError(
            "need at least two successful probes to fit a memory slope, "
            f"got {len(points)}"
        )
    n = len(points)
    mean_batch = sum(batch for batch, _ in points) / n
    mean_peak = sum(peak for _, peak in points) / n
    sxx = sum((batch - mean_batch) ** 2 for batch, _ in points)
    if sxx == 0:
        raise ValueError("all probes used the same batch; cannot fit a slope")
    sxy = sum(
        (batch - mean_batch) * (peak - mean_peak) for batch, peak in points
    )
    slope = sxy / sxx
    intercept = mean_peak - slope * mean_batch
    residual = max(
        abs(peak - (intercept + slope * batch)) for batch, peak in points
    )
    return intercept, slope, residual


def recommend_batch(pairs, budget_mb: float) -> tuple[int, float]:
    """Largest batch whose predicted peak is under ``budget_mb``.

    The batch is rounded down to a power of two. Returns
    ``(recommended_batch, fit_residual_mb)``. Raises ValueError with fewer
    than two successful probes — do not invent a number.
    """

    points = [(int(batch), float(peak)) for batch, peak in pairs]
    if len(points) < 2:
        raise ValueError(
            "cannot recommend a batch from fewer than two successful probes "
            f"(got {len(points)}); probe at least two batch sizes first"
        )
    intercept, slope, residual_bytes = fit_linear(points)
    budget_bytes = float(budget_mb) * 2**20
    if slope <= 0:
        # Memory does not grow with batch: the largest probed batch fits.
        largest = max(batch for batch, _ in points)
        return _round_down_pow2(largest), residual_bytes / 2**20
    raw = (budget_bytes - intercept) / slope
    if raw < 1:
        return 0, residual_bytes / 2**20
    return _round_down_pow2(int(raw)), residual_bytes / 2**20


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

    The returned dict also carries ``probes``: the ``(batch, peak_bytes)``
    pairs measured for every successful trial, for fitting a memory slope.
    """

    probes: dict[int, int] = {}

    def _record(batch: int) -> None:
        peak = _peak_bytes(device)
        if peak is not None:
            probes[batch] = max(peak, probes.get(batch, 0))

    if not probe(scene, 1, device=device, dtype=dtype, model=model):
        return {"max_batch": 0, "peak_mb": None, "cap_hit": False, "probes": []}

    _record(1)

    good, bad = 1, None
    while good * 2 <= cap:
        trial = good * 2
        if probe(scene, trial, device=device, dtype=dtype, model=model):
            good = trial
            _record(trial)
        else:
            bad = trial
            break

    if bad is not None:
        while bad - good > 1:
            mid = (good + bad) // 2
            if probe(scene, mid, device=device, dtype=dtype, model=model):
                good = mid
                _record(mid)
            else:
                bad = mid

    # Re-run the winner so peak memory reflects the batch we report.
    _reset(device)
    with torch.no_grad():
        _touch(scene, good, device, dtype, model)
    _record(good)

    return {
        "max_batch": good,
        "peak_mb": _peak_mb(device),
        "cap_hit": good >= cap,
        "probes": sorted([batch, peak] for batch, peak in probes.items()),
    }


def fit_report(
    scene: phy.Scene,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    model: torch.nn.Module | None = None,
    budget_mb: float | None = None,
    cap: int = 8192,
    recommend: bool = False,
) -> dict:
    """Largest batch plus how much of a stated memory budget it consumes.

    With ``recommend=True`` (and a ``budget_mb``), also returns the largest
    batch whose *predicted* peak is under budget, fitted from the measured
    memory slope, plus the fit residual. Refuses to extrapolate from fewer
    than two successful probes. Without ``recommend`` the report is exactly
    as before.
    """

    result = max_batch(scene, device=device, dtype=dtype, model=model, cap=cap)
    probes = result.pop("probes")
    peak = result["peak_mb"]
    headroom = None
    if peak is not None and budget_mb:
        headroom = round(100.0 * (1.0 - peak / budget_mb), 1)
    report = {
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "n_fft": scene.n_fft,
        "n_tx": scene.n_tx,
        "n_rx": scene.n_rx,
        **result,
        "budget_mb": budget_mb,
        "headroom_pct": headroom,
    }
    if recommend:
        if not budget_mb:
            raise ValueError("--recommend needs a memory budget (--budget-mb)")
        recommended, residual_mb = recommend_batch(probes, budget_mb)
        report["probes"] = [[batch, peak] for batch, peak in probes]
        report["recommended_batch"] = recommended
        report["fit_residual_mb"] = round(residual_mb, 1)
    return report
