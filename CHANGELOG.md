# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned

- ONNX export and ONNX Runtime latency column ([#1](https://github.com/abinivesh-m/edge6g/issues/1))
- Sionna 3GPP CDL channel adapter behind `--backend sionna` ([#2](https://github.com/abinivesh-m/edge6g/issues/2))
- NVTX ranges and `torch.profiler` summary behind `--profile` ([#3](https://github.com/abinivesh-m/edge6g/issues/3))
- 2×4 and 4×4 antenna configurations ([#4](https://github.com/abinivesh-m/edge6g/issues/4))
- Budget-aware batch recommendation from a measured memory-per-sample slope ([#5](https://github.com/abinivesh-m/edge6g/issues/5))

## [0.1.0] - 2026-12-06

### Added

- `edge6g doctor`: Python, torch, CUDA, Sionna, and GPU report with a memory
  preset that fits the detected card.
- `edge6g fit`: exponential-then-bisect probe for the largest batch that fits a
  VRAM budget, with peak-memory headroom.
- `edge6g bench`: device × dtype × SNR sweep reporting NMSE, eager latency,
  CUDA-graph latency, and peak device memory in one row.
- `phy.py`: 2×2 MIMO-OFDM link with an AR Rayleigh channel, calibrated AWGN,
  LS interpolation, MMSE shrinkage, and a 12k-parameter residual CNN.
- CUDA-graph capture and replay timing (`graph.py`).
- `scripts/measure.py` to regenerate the README tables and chart.
- CI on Python 3.10–3.12, a Docker image, Apache-2.0 license, and seeded,
  reproducible results.

### Fixed

- Pilot interpolation placed pilots at `(n_fft-1)/(P-1)` instead of at
  `pilot_freq`; replaced with true index-based interpolation and constant hold
  on the tail.
- Observation noise used `σ = 1/√snr`, reporting ~3 dB worse than the requested
  SNR; corrected to `σ = √(1/(2·snr))` for complex noise power.
- Benchmarks timed the channel generator's 64-iteration Python loop instead of
  the estimator.
- NMSE was computed in the inference dtype, letting fp16 squared errors
  underflow to zero; the metric path now uses float64.

[Unreleased]: https://github.com/abinivesh-m/edge6g/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/abinivesh-m/edge6g/releases/tag/v0.1.0
