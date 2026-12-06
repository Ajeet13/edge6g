# edge6g

**6G physical-layer simulation on the GPU you already own.**

[![ci](https://github.com/abinivesh-m/edge6g/actions/workflows/ci.yml/badge.svg)](https://github.com/abinivesh-m/edge6g/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](pyproject.toml)
[![pytorch](https://img.shields.io/badge/pytorch-2.11-ee4c2c.svg)](https://pytorch.org)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

Most 6G research code assumes a datacenter accelerator. `edge6g` answers the
question a student with a laptop actually has: **what fits, how fast is it, and
what does the accuracy cost?**

It measures channel-estimation quality *and* the resources required to get it —
on CPU, on a consumer GPU, in fp32 and fp16, eager and as a CUDA graph — and
puts every number in the same row.

![edge6g architecture](docs/architecture.svg)

---

## Quickstart

```bash
git clone https://github.com/abinivesh-m/edge6g
cd edge6g
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /cpu
pip install -e ".[dev]"
pip install -e ".[sionna]"    # optional: 3GPP CDL channels via NVIDIA Sionna
pip install -e ".[onnx]"      # optional: ONNX Runtime latency column

edge6g doctor
```

```
$ edge6g doctor
python      3.11.0  (Windows-10-10.0.26300-SP0)
torch       2.11.0+cu128  [CUDA]
cuda        12.8
sionna      2.2.1
gpu         NVIDIA GeForce RTX 3050 6GB Laptop GPU  6.0 GB  sm_86  driver 610.91
preset      batch=16  float16  fft=256  (fits 6 GB)
```

Three commands, three questions:

```bash
edge6g doctor                                # what hardware am I actually on?
edge6g fit --device cuda --budget-mb 6144    # largest batch that fits, and headroom
edge6g bench --device cpu,cuda --dtype float32,float16 \
             --snr 0,10,20 --steps 500 --graph --onnx
edge6g bench --device cuda --backend sionna --cdl C   # 3GPP CDL-C, needs .[sionna]
```

`bench` writes `results/results.json` and `results/nmse.png`, then prints:

```
device  dtype      snr  ms/step  ms/graph  ms/onnx  peak MB      ls    mmse  neural
---------------------------------------------------------------------------------
cuda    float16     10    1.06     0.32       -       4.1  0.2080  0.1996  0.1931
```

Every row is reproducible from `--seed`; rerun the same command and diff the
JSON.

---

## Why this exists

- **Accuracy numbers are cheap; resource numbers are not.** A paper reports
  NMSE and omits that it needed 40 GB of VRAM. This tool reports NMSE, latency,
  and peak device memory *in the same row*, so a result without its cost is
  impossible to publish from it.
- **Nobody tells you the batch size.** You find out by crashing. `edge6g fit`
  probes the real ceiling on your card, per dtype, per scene.
- **On consumer hardware the bottleneck is often the driver, not the math.**
  Per-kernel launch overhead costs tens of microseconds per launch on Windows;
  a twenty-op estimator can be launch-bound and nobody notices because nobody
  measures it. `--graph` does, and `ms/onnx` shows the deployed alternative.

---

## Measured results

RTX 3050 Laptop (6 GB, sm_86) and Intel i5-14450HX. Scene: 2×2 MIMO-OFDM,
64 subcarriers, 8 symbols, pilots every 4th subcarrier, batch 8, eval batch 64,
500 training steps, median of 5 timed repeats of 50 calls, **idle machine**.
Regenerate with `python scripts/measure.py --steps 500 --iters 50 --onnx --sionna`.
Absolute numbers are a property of this machine, not a constant; the shape of the
table is the claim. (An earlier version of this table measured a 4.2 ms eager
/ 0.22 ms graph gap on a GPU that had just finished a long run; re-measured on
an idle card, eager is ~0.85 ms and graph ~0.35 ms.)

| device | dtype | SNR | eager ms | graph ms | **onnx ms** | peak MB | LS | MMSE | neural |
|---|---|---|---|---|---|---|---|---|---|
| CPU | fp32 | 0 dB | 3.13 | – | 7.71 | – | 0.8461 | 0.5233 | **0.4463** |
| CPU | fp32 | 10 dB | 3.19 | – | 7.43 | – | 0.2108 | 0.2025 | **0.1958** |
| CPU | fp32 | 20 dB | 3.72 | – | 8.11 | – | 0.1475 | 0.1471 | **0.1450** |
| 3050 | fp32 | 0 dB | 0.82 | 0.350 | 0.679 | 8.1 | 0.8419 | 0.5179 | **0.4406** |
| 3050 | fp32 | 10 dB | 0.87 | 0.346 | 0.865 | 8.1 | 0.2080 | 0.1996 | **0.1931** |
| 3050 | fp32 | 20 dB | 0.86 | 0.346 | 0.694 | 8.1 | 0.1448 | 0.1444 | **0.1425** |
| 3050 | fp16 | 0 dB | 0.89 | 0.242 | – | 4.1 | 0.8422 | 0.5180 | **0.4415** |
| 3050 | fp16 | 10 dB | 1.06 | 0.320 | – | 4.1 | 0.2080 | 0.1996 | **0.1931** |
| 3050 | fp16 | 20 dB | 1.01 | 0.287 | – | 4.1 | 0.1448 | 0.1444 | **0.1425** |

`onnx ms` is ONNX Runtime on `CUDAExecutionProvider` for GPU rows (float32 only;
the timed region includes a host→device copy, which is what a deployment pays)
and `CPUExecutionProvider` for CPU rows. Empty fp16 cells are not zero: ONNX is
exported in fp32 and an fp16 row would silently be fp32.

Three things fall out of this table, and only the first is the usual story:

1. **fp16 halves peak memory (8.1 → 4.1 MB) with no measurable NMSE change.**
   At 10 dB the fp32 and fp16 neural estimates agree to four decimals.
2. **CUDA graphs cut latency ~2.5× (fp32) and ~3× (fp16)** — 0.87 → 0.35 ms and
   1.06 → 0.32 ms. The estimator is 20-odd small kernels, so eager execution is
   mostly launch overhead, and the total is far below any FLOP-based estimate.
   We measured ~11× and ~19× on a GPU that had just finished a long run and
   could not reproduce it on an idle card; the honest number on this hardware is
   ~2.5–3×. Re-measure on your own machine before quoting a ratio.
3. **The neural gain shrinks with SNR** — ~55% lower NMSE at 0 dB, ~3% at 10 dB,
   ~1% at 20 dB. That is the expected shape: at high SNR there is little left
   to denoise. A tool that reported only 0 dB would be flattering itself.

Batch capacity at the 8192 probe cap: fp32 peaks at 800 MB, fp16 at 400 MB —
87% and 93.5% of a 6 GB card left free at this scene size. `fit` reports where
the real ceiling is on your card for your scene.

### 3GPP CDL channels (optional, NVIDIA Sionna)

The default channel is a deliberately compact synthetic model. Real propagation
structure is one flag away, using [NVIDIA Sionna](https://github.com/NVlabs/sionna):

```bash
pip install -e ".[sionna]"
edge6g bench --device cuda --backend sionna --cdl C --snr 0,10,20
```

`src/edge6g/channel_sionna.py` wraps `sionna.phy.channel.tr38901.CDL`
(CDL-A/B/C/D/E) + `GenerateOFDMChannel` and returns exactly the same
`(B, tx, rx, sym, sc, 2)` tensor as `phy.channel`, normalised to unit average
power. Nothing downstream changes: same LS/MMSE/neural estimators, same timing,
same memory accounting. Sionna is an optional dependency; a missing install is a
clear error, never a silent fallback. Generation uses `sionna.phy.config.seed`,
reseeded per draw from the harness generator, and stays **outside** `ms/step`.

On this scene CDL is *cleaner* than the synthetic AR model — CDL has no
per-subcarrier independent noise, so interpolation has less to recover. Same
500-step run, CUDA fp32/fp16, median of 5×50:

**3GPP CDL-A** (`--backend sionna --cdl A`), RTX 3050, 500 training steps:

| device | dtype | SNR | eager ms | graph ms | peak MB | LS | MMSE | neural |
|---|---|---|---|---|---|---|---|---|
| 3050 | fp32 | 0 dB | 0.90 | 0.346 | 8.1 | 0.7021 | 0.4268 | **0.2070** |
| 3050 | fp32 | 10 dB | 0.83 | 0.347 | 8.1 | 0.0702 | 0.0664 | **0.0273** |
| 3050 | fp32 | 20 dB | 0.83 | 0.349 | 8.1 | 0.0070 | 0.0070 | **0.0033** |
| 3050 | fp16 | 10 dB | 1.08 | 0.196 | 4.1 | 0.0702 | 0.0664 | **0.0277** |

**3GPP CDL-C** (`--backend sionna --cdl C`), RTX 3050, 500 training steps:

| device | dtype | SNR | eager ms | graph ms | peak MB | LS | MMSE | neural |
|---|---|---|---|---|---|---|---|---|
| 3050 | fp32 | 0 dB | 0.87 | 0.346 | 8.1 | 0.7020 | 0.4215 | **0.2010** |
| 3050 | fp32 | 10 dB | 0.81 | 0.346 | 8.1 | 0.0702 | 0.0659 | **0.0276** |
| 3050 | fp32 | 20 dB | 0.89 | 0.351 | 8.1 | 0.0070 | 0.0070 | **0.0032** |
| 3050 | fp16 | 10 dB | 1.01 | 0.196 | 4.1 | 0.0702 | 0.0659 | **0.0273** |

**CDL numbers are not comparable to the AR numbers above.** The two backends
have different frequency selectivity, so absolute NMSE differs. Compare
estimators *within* a backend and compare a row against itself. Absolute
latency and memory are comparable because the tensor shape and every measured
stage are identical. Full tables: `results/cdl.json`, and `scripts/measure.py`
emits `<!-- cdl-a -->` / `<!-- cdl-c -->` blocks.

![NMSE vs SNR](docs/nmse.png)

### Reproduce it

```bash
python scripts/measure.py --steps 500 --iters 50 --onnx --sionna
```

This rewrites `results/results.json`, `results/nmse.png`, and the two tables
above. Numbers are a property of the machine, not the README — a different GPU
produces a different table, which is the point.

Rows from other machines live in the [community leaderboard](docs/LEADERBOARD.md).
If your GPU is not there, that is a one-command contribution.

---

## Architecture

| module | responsibility |
|---|---|
| `phy.py` | Scene, AR Rayleigh channel, pilot observation with calibrated AWGN, LS / MMSE / CNN estimators, float64 NMSE |
| `channel_sionna.py` | Optional 3GPP CDL backend (NVIDIA Sionna), same tensor contract as `phy.channel` |
| `onnx_export.py` | Optional ONNX export + ONNX Runtime timing (`--onnx`) |
| `fit.py` | Exponential-then-bisect probe for the largest batch that fits a VRAM budget |
| `graph.py` | CUDA-graph capture and replay latency |
| `bench.py` | Device × dtype × SNR sweep, timing harness, JSON writer, chart |
| `doctor.py` | Hardware, CUDA, and VRAM report with a fitting preset |
| `cli.py` | `doctor`, `fit`, `bench` subcommands |

The design constraint is that **one forward function serves every measurement**
(`bench._forward`). Accuracy, eager latency, graph latency, and peak memory all
call the same code path, so a row cannot accidentally compare two different
estimators.

---

## What is actually modelled

`phy.py` is a compact MIMO-OFDM link in ~210 lines of PyTorch:

- **Default channel:** a frequency-selective Rayleigh channel generated by a
  first-order AR process across subcarriers, so interpolation is a real problem
  rather than a scalar scaling. **3GPP CDL** (CDL-A…E) is available via
  `--backend sionna`, unchanged everywhere else.
- Pilot observations at every `pilot_freq`-th subcarrier with AWGN calibrated to
  the requested Es/N0 (complex noise, so `σ² = 1/(2·snr)`).
- Three estimators: pilot least-squares with linear interpolation (LS), the
  scalar MMSE shrinkage `snr/(1+snr)`, and a 12k-parameter residual 1-D CNN
  trained on the same distribution (`neural`).
- Complex baseband as a trailing dimension of 2, so the identical tensor code
  runs in fp32 and fp16 on CPU and CUDA without complex dtypes.

Training happens per operating point, in fp32, then the weights are cast to the
inference dtype — the same split practitioners use (train fp32, deploy fp16),
so the only difference between fp32 and fp16 rows is inference precision.

---

## Honest limitations

- The default channel is synthetic (AR Rayleigh). `--backend sionna` switches to
  3GPP CDL, but neither is ray-traced, and **CDL numbers are not comparable to
  AR numbers** — different channel statistics, so absolute NMSE differs.
  Numbers are internally consistent per backend, not comparable to published
  results from a full 3GPP link-level simulator with a full receiver.
- Timings are wall-clock on a shared laptop. CPU latency on this hybrid
  P-core/E-core CPU fluctuates several-fold with host load; treat CPU latency
  as indicative and GPU latency as the result.
- **GPU latency is sensitive to clock state.** A card that has just finished a
  long run can measure a small convolution several times slower than the same
  call minutes later. Re-run on an idle machine before believing a ratio; we
  have a concrete example in the methodology.
- `ms_step` measures the **estimator path** (LS interpolation plus the model),
  not channel generation or training. `ms_onnx` adds ONNX Runtime `session.run`
  but still excludes export and session creation.
- `ms_onnx` is float32 only. On this machine ONNX Runtime on CPU is **slower**
  than eager PyTorch; the column exists for GPU/deployment comparison, and the
  `onnx_provider` field in `results.json` records what actually ran.
- `fit` stops at an 8192-batch probe cap by default. At 64 subcarriers this
  scene never reaches the cap, so the reported headroom means "not memory
  bound here", not "cannot exceed 8192".
- fp16 on CPU is skipped rather than emulated — `conv1d` has no CPU fp16
  kernel, and a silent fallback would make the comparison a lie. The same rule
  applies to fp16 ONNX export.
- No TensorRT export yet; ONNX is the portable path, TensorRT would be a third
  provider. Tracked in issues.

---

## Roadmap

- [x] `doctor`, `fit`, `bench` with JSON + chart output
- [x] CUDA-graph replay timing alongside eager
- [x] CI on CPU, Docker image, seed-reproducible results
- [x] ONNX export + ONNX Runtime latency column (`--onnx`) — [#1](https://github.com/abinivesh-m/edge6g/issues/1)
- [x] Sionna 3GPP CDL channel adapter (`--backend sionna`, CDL-A…E) — [#2](https://github.com/abinivesh-m/edge6g/issues/2)
- [ ] NVTX ranges + `torch.profiler` summary (`--profile`) — [#3](https://github.com/abinivesh-m/edge6g/issues/3)
- [ ] 2×4 and 4×4 antenna configurations — [#4](https://github.com/abinivesh-m/edge6g/issues/4)
- [ ] Budget-aware batch recommendation from a measured memory-per-sample slope — [#5](https://github.com/abinivesh-m/edge6g/issues/5)

---

## Contributing

Issues labelled [`good first issue`](https://github.com/abinivesh-m/edge6g/labels/good%20first%20issue)
are scoped to a single file and a single command to verify. If you have a
consumer GPU, **add your row to the [leaderboard](docs/LEADERBOARD.md)** — that
is the most useful contribution this project can receive, and it takes one
`scripts/measure.py` run plus a PR.

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.
New here? Start with [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) to understand
what every column means before it means something wrong.

---

## Citation

If you use `edge6g` in academic work, cite it via
[CITATION.cff](CITATION.cff):

```bibtex
@software{edge6g,
  author  = {Abinivesh M},
  title   = {edge6g: 6G physical-layer simulation and neural-receiver benchmarking on consumer GPUs},
  year    = {2026},
  url     = {https://github.com/abinivesh-m/edge6g},
  license = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
