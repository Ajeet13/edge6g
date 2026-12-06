# Methodology

Every column in the results table has a precise meaning. This page defines each
one, states what is and is not included, and gives the signal model. If a number
in the README cannot be derived from this page, that is a bug — please open an
issue.

## Signal model

A 2×2 MIMO-OFDM link with `n_fft` subcarriers and `n_sym` symbols.

**Channel.** Each transmit–receive pair is a frequency-selective Rayleigh
channel drawn as a first-order AR process across subcarriers:

```
h[0] = w[0]
h[k] = ρ·h[k-1] + √(1 − ρ²)·w[k],   w[k] ~ CN(0, 1),  ρ = coherence
```

`ρ` is a stand-in for coherence bandwidth: larger `ρ` means smoother frequency
response and easier interpolation. The realisation is then scaled so that
`E[|h|²] = 1`. Adjacent subcarriers are correlated, which is what makes
interpolation a real problem instead of a scalar gain.

**Observation.** Pilots are placed every `pilot_freq` subcarriers. With complex
baseband stored as two real components, the noise variance per component is

```
σ² = 1 / (2·snr),      snr = 10^(SNR_dB / 10)
```

so the complex noise power is `1/snr` and the observed Es/N0 equals the
requested value. (An earlier version used `σ = 1/√snr`, which reports 3 dB worse
than requested; see `CHANGELOG.md`.)

**Estimators.**

| name | definition |
|---|---|
| `ls` | pilot least-squares with linear interpolation on true subcarrier indices; the final interval is held constant because there is no right-hand pilot |
| `mmse` | `ls · snr/(1+snr)`, the scalar MMSE shrinkage under a unit-variance prior |
| `neural` | a 12k-parameter residual 1-D CNN applied to the LS estimate, trained per operating point |

## Columns

| column | unit | what it includes | what it excludes |
|---|---|---|---|
| `ls` / `mmse` / `neural` | NMSE | estimator output vs. ground-truth `h`, summed over the evaluation batch | — |
| `ms/step` (eager) | ms | `phy.ls` + optional model forward | channel generation, observation noise, training, JSON/plot I/O |
| `ms/graph` | ms | one CUDA-graph replay of the same forward | capture cost, first-run lazy initialisation |
| `ms/onnx` | ms | one ONNX Runtime `session.run` on the same input | export time (paid once), session creation |
| `peak MB` | MiB | peak CUDA allocation **added by** one inference forward, i.e. peak minus the baseline held on entry | the float64 metric path, training, plotting, anything already resident (weights, channel backend caches) |
| `max batch` | samples | largest batch that completed inside the VRAM budget during `fit` | anything after the probe |
| `headroom` | % | `(budget − peak) / budget` at the reported batch | — |

### NMSE

```
NMSE = Σ|ĥ − h|² / Σ|h|²
```

Accumulated in **float64 regardless of inference dtype**. In fp16 a squared
error near `1e-8` underflows to zero, which would report a perfect estimator
that does not exist.

### Latency

- Warm-up: 3 untimed calls, then `torch.cuda.synchronize()`.
- Timing: 5 independent repeats of `iters` calls each; the **median** of the
  five is reported.
- Median rather than minimum because a shared laptop produces occasional
  transient fast windows that never recur; the minimum would report a speedup
  nobody can reproduce.
- Eager latency includes per-kernel launch overhead. On Windows that overhead is
  on the order of 10–100 µs per kernel depending on driver and clock state, so a
  twenty-op estimator can spend most of its eager time waiting on the CPU. That
  is why `ms/graph` exists and why the two columns are always reported together.

### ONNX Runtime

`--onnx` adds a third latency column: the same estimator, exported to ONNX with a
dynamic batch axis, executed by ONNX Runtime on the requested device.

- The graph is traced on CPU from a copy of the model. The graph is
  device-agnostic, so Runtime still executes it on the GPU provider; tracing on
  the accelerator only invites mixed-device errors during constant folding.
- The timed region is `session.run` with a NumPy input on the host, so for the
  CUDA provider it **includes the host-to-device copy of every call**. That is
  what a deployment actually pays, but it is why ONNX can be slower than
  `ms/graph` for a model this small.
- `onnx_provider` in `results.json` records which provider was really used.
  `CPUExecutionProvider` means the CUDA provider failed to load — usually a CUDA
  or cuDNN version mismatch — and the row must be read as CPU-only.
- float32 only. An fp16 graph on the CPU provider would silently run as fp32 and
  look cheap for the wrong reason, so fp16 rows leave the column empty.

### Clock state matters

GPU latency is sensitive to the card's power state. A laptop that has just
finished a long run can measure a 12k-parameter convolution several times slower
than the same call minutes later, at the same temperature and utilisation. This
is not noise to be averaged away; it is a different operating point. If eager
and graph numbers look implausibly far apart, re-run both on an idle machine
before believing the ratio. `edge6g` reports the median of five repeats for this
reason, and the README states when a table was measured.

### Peak memory

Measured with `torch.cuda.reset_peak_memory_stats()` immediately before a single
inference forward and read with `max_memory_allocated()` immediately after. The
accuracy pass runs *before* the reset, so the temporary float64 cast cannot
inflate — or flatter — the reported peak.

### Batch capacity

`edge6g fit` doubles the batch until the allocation fails or the probe cap is
reached, then bisects between the last success and the first failure. It reports
the last batch that completed, the peak allocation at that batch, and the budget
headroom. At small scenes the cap (8192 by default) is reached before memory, in
which case headroom means "not memory bound here", not "unbounded".

## Reproducing a row

```bash
edge6g bench --device cuda --dtype float16 --snr 10 --steps 500 --iters 50 --graph
```

Same `--seed`, same machine, same versions → same JSON. Different hardware is
expected to produce different numbers; that is the measurement, not noise.

## Channel backends

`--backend ar` (default) is the dependency-free first-order AR Rayleigh model
described above. `--backend sionna` swaps in a 3GPP CDL channel generated by
NVIDIA Sionna:

```bash
edge6g bench --backend sionna --cdl A --device cuda --snr 0,10,20
```

- The adapter in `channel_sionna.py` returns the same `(B, tx, rx, sym, sc, 2)`
  contract with unit average power, so every estimator and every measurement
  column is unchanged by the choice of backend.
- Sionna generates in single precision; the result is normalised and only then
  cast to the inference dtype, so an fp16 row still differs from fp32 by
  inference precision alone.
- Sionna draws from `sionna.phy.config.seed`, not `torch.manual_seed()`. The
  adapter reseeds it per draw from the harness generator, so a run is
  reproducible while successive draws stay independent.
- Channel generation is excluded from `ms/step` for both backends: it is
  identical for every estimator, and timing it would measure the generator.

CDL is not directly comparable to AR in absolute NMSE — the two have different
frequency selectivity. Compare estimators *within* a backend, and compare the
backend row against itself.

