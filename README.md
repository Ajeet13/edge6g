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
             --snr 0,10,20 --steps 500 --graph
```

`bench` writes `results/results.json` and `results/nmse.png`, then prints:

```
device  dtype      snr  ms/step  ms/graph  peak MB      ls    mmse  neural
--------------------------------------------------------------------------
cuda    float16     10    4.221     0.219      4.1  0.2080  0.1996  0.1931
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
  Windows charges ~95 µs per kernel launch; a twenty-op estimator can be
  launch-bound and nobody notices because nobody measures it. `--graph` does.

---

## Measured results

RTX 3050 Laptop (6 GB, sm_86) and Intel i5-14450HX. Scene: 2×2 MIMO-OFDM,
64 subcarriers, 8 symbols, pilots every 4th subcarrier, batch 8, 500 training
steps, median of 5 timed repeats. Regenerate with `python scripts/measure.py`.

| device | dtype | SNR | eager ms | graph ms | peak MB | LS | MMSE | neural |
|---|---|---|---|---|---|---|---|---|
| CPU | fp32 | 0 dB | 16.97 | – | – | 0.8461 | 0.5233 | **0.4466** |
| CPU | fp32 | 10 dB | 16.38 | – | – | 0.2108 | 0.2025 | **0.1957** |
| CPU | fp32 | 20 dB | 17.39 | – | – | 0.1475 | 0.1471 | **0.1450** |
| 3050 | fp32 | 0 dB | 4.12 | 0.364 | 8.2 | 0.8419 | 0.5179 | **0.4406** |
| 3050 | fp32 | 10 dB | 4.23 | 0.383 | 8.2 | 0.2080 | 0.1996 | **0.1931** |
| 3050 | fp32 | 20 dB | 4.29 | 0.358 | 8.2 | 0.1448 | 0.1444 | **0.1425** |
| 3050 | fp16 | 0 dB | 4.45 | **0.220** | 4.1 | 0.8422 | 0.5180 | **0.4408** |
| 3050 | fp16 | 10 dB | 4.22 | **0.219** | 4.1 | 0.2080 | 0.1996 | **0.1931** |
| 3050 | fp16 | 20 dB | 4.27 | **0.223** | 4.1 | 0.1448 | 0.1444 | **0.1424** |

Three things fall out of this table, and only the first is the usual story:

1. **fp16 halves peak memory (8.2 → 4.1 MB) with no measurable NMSE change.**
   At 10 dB the fp32 and fp16 neural estimates agree to four decimals.
2. **CUDA graphs cut latency 11× (fp32) and 19× (fp16)** — 4.23 ms → 0.22 ms.
   The estimator is 20-odd small kernels; on Windows each launch costs ~95 µs,
   so eager execution is almost entirely launch overhead. This is the single
   most useful number in the table and it is invisible in any FLOP-based
   analysis.
3. **The neural gain shrinks with SNR** — 48% lower NMSE at 0 dB, 7% at 10 dB,
   1.6% at 20 dB. That is the expected shape: at high SNR there is little left
   to denoise. A tool that reported only 0 dB would be flattering itself.

Batch capacity at the 8192 probe cap: fp32 peaks at 800 MB, fp16 at 400 MB —
87% and 93.5% of a 6 GB card left free at this scene size. `fit` reports where
the real ceiling is on your card for your scene.

![NMSE vs SNR](docs/nmse.png)

### Reproduce it

```bash
python scripts/measure.py --steps 500 --iters 50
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

- A frequency-selective Rayleigh channel generated by a first-order AR process
  across subcarriers, so interpolation is a real problem rather than a scalar
  scaling.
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

- The channel is synthetic (AR Rayleigh), not 3GPP CDL/TDL and not ray-traced.
  Numbers are internally consistent, not comparable to published Sionna
  results. A Sionna-backed adapter is the top roadmap item for exactly this
  reason.
- Timings are wall-clock on a shared laptop. CPU latency on this hybrid
  P-core/E-core CPU fluctuates several-fold with host load; treat CPU latency
  as indicative and GPU latency as the result.
- `ms_step` measures the **estimator path** (LS interpolation plus the model),
  not channel generation or training.
- `fit` stops at an 8192-batch probe cap by default. At 64 subcarriers this
  scene never reaches the cap, so the reported headroom means "not memory
  bound here", not "cannot exceed 8192".
- fp16 on CPU is skipped rather than emulated — `conv1d` has no CPU fp16
  kernel, and a silent fallback would make the comparison a lie.
- No ONNX or TensorRT export yet; that is v0.2 and tracked in
  [#1](https://github.com/abinivesh-m/edge6g/issues/1).

---

## Roadmap

- [x] `doctor`, `fit`, `bench` with JSON + chart output
- [x] CUDA-graph replay timing alongside eager
- [x] CI on CPU, Docker image, seed-reproducible results
- [ ] ONNX export + ONNX Runtime latency column — [#1](https://github.com/abinivesh-m/edge6g/issues/1)
- [ ] Sionna 3GPP CDL channel adapter (`--backend sionna`) — [#2](https://github.com/abinivesh-m/edge6g/issues/2)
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
