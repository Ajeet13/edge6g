"""A compact MIMO-OFDM link, small enough to run on a laptop.

Complex baseband is carried as a trailing dimension of 2 (real, imag), so one
tensor layout works in fp32 and fp16, on CPU and CUDA, without complex dtypes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

DTYPES = {"float32": torch.float32, "float16": torch.float16}


@dataclass(frozen=True)
class Scene:
    """A MIMO-OFDM link: ``n_tx`` streams over ``n_fft`` subcarriers."""

    n_tx: int = 2
    n_rx: int = 2
    n_fft: int = 64
    n_sym: int = 8
    pilot_freq: int = 4
    coherence: float = 0.9

    def pilots(self, device=None) -> torch.Tensor:
        return torch.arange(0, self.n_fft, self.pilot_freq, device=device)


def channel(
    scene: Scene,
    batch: int,
    *,
    generator: torch.Generator | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Frequency-selective Rayleigh channel, shape ``(B, tx, rx, sym, sc, 2)``.

    Adjacent subcarriers are correlated by a first-order AR process, which is
    what makes interpolation non-trivial and gives the neural estimator
    something to learn beyond a scalar shrinkage.
    """

    shape = (batch, scene.n_tx, scene.n_rx, scene.n_sym, scene.n_fft, 2)
    eps = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    h = torch.empty_like(eps)
    c = scene.coherence
    gain = float((1.0 - c * c) ** 0.5)
    h[..., 0, :] = eps[..., 0, :]
    for k in range(1, scene.n_fft):
        h[..., k, :] = c * h[..., k - 1, :] + gain * eps[..., k, :]
    rms = h.pow(2).sum(dim=-1, keepdim=True).mean().sqrt()
    return h / rms


def observe(
    scene: Scene,
    h: torch.Tensor,
    snr_db: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Noisy channel observations at pilot resource elements."""

    snr = 10.0 ** (snr_db / 10.0)
    # Complex noise power is 2*sigma^2, so sigma = 1/sqrt(2*snr) gives the
    # requested Es/N0 rather than 3 dB worse than requested.
    sigma = float((1.0 / (2.0 * snr)) ** 0.5)
    idx = scene.pilots(h.device)
    y = h[..., idx, :]
    noise = torch.randn(y.shape, generator=generator, device=h.device, dtype=h.dtype)
    return y + noise * sigma


def as_conv(x: torch.Tensor) -> torch.Tensor:
    """``(..., K, 2)`` -> ``(B*K_lead, 2, K)`` for 1-D convolutions."""

    return x.reshape(-1, x.shape[-2], x.shape[-1]).transpose(1, 2)


def from_conv(x: torch.Tensor, lead: tuple[int, ...]) -> torch.Tensor:
    """Inverse of :func:`as_conv` for a known leading shape."""

    return x.transpose(1, 2).reshape(*lead, x.shape[-1], 2)


def ls(scene: Scene, y: torch.Tensor) -> torch.Tensor:
    """Pilot least-squares with linear interpolation onto the full grid.

    Interpolation is done against real subcarrier indices, not by treating the
    pilot grid as a uniformly resampled image. ``F.interpolate`` would place
    pilot 1 at output index ``(n_fft-1)/(P-1)`` instead of ``pilot_freq``, which
    corrupts the estimate and is not what an LS estimator does. The last pilots
    are held constant, since there is nothing to the right to interpolate with.
    """

    n_p = y.shape[-2]
    idx = scene.pilots(y.device)
    if not torch.jit.is_tracing() and idx.numel() != n_p:
        raise ValueError(f"expected {idx.numel()} pilots, got {n_p}")

    t_idx = torch.arange(scene.n_fft, device=y.device)
    left = torch.clamp(t_idx // scene.pilot_freq, max=n_p - 1)
    right = torch.clamp(left + 1, max=n_p - 1)
    x_left = (left * scene.pilot_freq).to(y.dtype)
    x_right = (right * scene.pilot_freq).to(y.dtype)
    span = (x_right - x_left).clamp_min(1.0)
    t = t_idx.to(y.dtype)
    weight = ((t - x_left) / span).clamp(0.0, 1.0)

    # Broadcast the (n_fft,) weight across every leading axis of ``y``.
    shape = (1,) * (y.dim() - 2) + (scene.n_fft, 1)
    w = weight.view(shape)
    yl = y[..., left, :]
    yr = y[..., right, :]
    return yl * (1.0 - w) + yr * w


def mmse_gain(snr_db: float) -> float:
    """Scalar MMSE shrinkage for a unit-variance prior: ``snr / (1 + snr)``."""

    snr = 10.0 ** (snr_db / 10.0)
    return snr / (1.0 + snr)


class NeuralDenoiser(torch.nn.Module):
    """A 12k-parameter residual 1-D CNN. Small on purpose: 6 GB is the target."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv1d(2, width, 5, padding=2),
            torch.nn.GELU(),
            torch.nn.Conv1d(width, width, 5, padding=2),
            torch.nn.GELU(),
            torch.nn.Conv1d(width, 2, 5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


def fit(
    scene: Scene,
    *,
    steps: int = 200,
    batch: int = 8,
    snr_db: float = 10.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    lr: float = 2e-3,
    seed: int = 0,
    width: int = 32,
    channel_fn=None,
) -> NeuralDenoiser:
    """Train the denoiser in fp32, then cast it to the requested inference dtype.

    Training in fp16 without loss scaling is a reliable way to produce NaNs, and
    a NaN would make the fp16 row meaningless. Training in fp32 and deploying in
    fp16 is also what practitioners actually do, and it means the only difference
    between the fp32 and fp16 rows is inference precision.
    """

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    model = NeuralDenoiser(width).to(device=device, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    source = channel_fn or channel
    for _ in range(steps):
        h = source(scene, batch, generator=gen, device=device, dtype=torch.float32)
        y = observe(scene, h, snr_db, generator=gen)
        pred = model(as_conv(ls(scene, y)))
        loss = F.mse_loss(pred, as_conv(h))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval().to(dtype=dtype)


@torch.no_grad()
def nmse(pred: torch.Tensor, true: torch.Tensor) -> float:
    # Compute in float64: a squared fp16 error is ~1e-8 and underflows to zero,
    # which would report a perfect estimator that does not exist.
    p = pred.double()
    t = true.double()
    return float((p - t).pow(2).sum() / t.pow(2).sum())


@torch.no_grad()
def evaluate(
    scene: Scene,
    snr_db: float,
    *,
    batch: int = 8,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    model: NeuralDenoiser | None = None,
    seed: int = 0,
    channel_fn=None,
) -> dict[str, float]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = (channel_fn or channel)(scene, batch, generator=gen, device=device, dtype=dtype)
    y = observe(scene, h, snr_db, generator=gen)
    h_ls = ls(scene, y)
    out = {
        "ls": nmse(h_ls, h),
        "mmse": nmse(h_ls * mmse_gain(snr_db), h),
    }
    if model is not None:
        out["neural"] = nmse(from_conv(model(as_conv(h_ls)), h_ls.shape[:-2]), h)
    return out
