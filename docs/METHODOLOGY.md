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
| `peak MB` | MiB | peak CUDA allocation during one inference forward | the float64 metric path, training, plotting |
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
- Eager latency on Windows is dominated by launch overhead (~95 µs/kernel), not
  arithmetic. That is why `ms/graph` exists.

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
