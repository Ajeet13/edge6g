"""Optional 3GPP CDL channel backend, implemented with NVIDIA Sionna.

Kept out of the core import path: Sionna pulls a large dependency tree. The CLI
opts in with ``--backend sionna``; everything else stays on the dependency-free
AR model.

The adapter returns exactly the tensor contract of :func:`edge6g.phy.channel` —
``(B, tx, rx, sym, sc, 2)``, unit average power — so ``observe``, ``ls`` and
``evaluate`` do not need to know which backend produced the channel.
"""

from __future__ import annotations

import torch

from .phy import Scene

_INSTALL = 'pip install -e ".[sionna]"'


class SionnaUnavailable(RuntimeError):
    """Raised when ``--backend sionna`` is requested without Sionna installed."""


def _torch_device(device: str) -> str:
    """Sionna wants an explicit index for CUDA devices."""

    return "cuda:0" if device == "cuda" else device


def _build(scene: Scene, cdl: str, carrier_frequency: float, delay_spread: float, device: str):
    """Construct a Sionna CDL + OFDM generator.

    Built per call on purpose: the model carries internal state, so a cached
    instance makes two runs with the same seed diverge. Construction is a few
    milliseconds after the first import.
    """
    try:
        from sionna.phy.channel import GenerateOFDMChannel
        from sionna.phy.channel.tr38901 import CDL
        from sionna.phy.channel.tr38901.antenna import AntennaArray
        from sionna.phy.ofdm import ResourceGrid
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SionnaUnavailable(
            f"Sionna is not installed. Install it with: {_INSTALL}"
        ) from exc

    def array(n_ant: int):
        return AntennaArray(
            num_rows=1,
            num_cols=n_ant,
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=carrier_frequency,
            device=device,
        )

    model = CDL(
        cdl,
        delay_spread=delay_spread,
        carrier_frequency=carrier_frequency,
        ut_array=array(scene.n_rx),
        bs_array=array(scene.n_tx),
        direction="downlink",
        device=device,
    )
    grid = ResourceGrid(
        num_ofdm_symbols=scene.n_sym,
        fft_size=scene.n_fft,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=1,
        device=device,
    )
    return GenerateOFDMChannel(model, grid, device=device)


def _seed(generator: torch.Generator | None) -> int | None:
    """Sionna draws from the global RNG, so derive a deterministic seed from ours."""

    if generator is None:
        return None
    draw = torch.randint(
        0, 2**31 - 1, (1,), generator=generator, device=generator.device
    )
    return int(draw.item())


def channel(
    scene: Scene,
    batch: int,
    *,
    cdl: str = "A",
    carrier_frequency: float = 3.5e9,
    delay_spread: float = 30e-9,
    generator: torch.Generator | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """A 3GPP CDL channel, shape ``(B, tx, rx, sym, sc, 2)``.

    Sionna generates in single precision; the result is normalised to unit
    average power and only then cast, so an fp16 row differs from fp32 by
    inference precision alone — the same rule the AR path follows.
    """

    dev = _torch_device(device)
    seed = _seed(generator)
    cuda_devices = [torch.cuda.current_device()] if dev.startswith("cuda") else []

    try:
        from sionna.phy.config import config
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SionnaUnavailable(
            f"Sionna is not installed. Install it with: {_INSTALL}"
        ) from exc

    # Sionna draws from config.torch_rng(), not torch's default generator, so
    # torch.manual_seed() alone does not make it reproducible. Reseeding per
    # call gives each draw a distinct, deterministic realisation.
    previous = config.seed
    with torch.random.fork_rng(devices=cuda_devices):
        if seed is not None:
            config.seed = seed
        try:
            gen = _build(
                scene, cdl.upper(), float(carrier_frequency), float(delay_spread), dev
            )
            # (B, num_rx, rx_ant, num_tx, tx_ant, sym, sc)
            h = gen(batch_size=batch)
        finally:
            config.seed = previous

    h = h[:, 0, :, 0]  # drop num_rx and num_tx (both 1) -> (B, rx_ant, tx_ant, sym, sc)
    h = h.permute(0, 2, 1, 3, 4)  # (B, tx_ant, rx_ant, sym, sc)
    h = torch.view_as_real(h)

    rms = h.pow(2).sum(dim=-1, keepdim=True).mean().sqrt()
    return (h / rms).to(device=dev, dtype=dtype)
