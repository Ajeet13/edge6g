# Leaderboard

Measured rows from real machines. No synthetic numbers, no vendor claims — every
entry states the command that produced it.

The project's own reference row is the maintainer's laptop, which is deliberately
unimpressive hardware:

| device | VRAM | dtype | SNR | eager ms | graph ms | peak MB | LS | MMSE | neural |
|---|---|---|---|---|---|---|---|---|---|
| RTX 3050 Laptop | 6 GB | fp32 | 10 dB | 4.23 | 0.383 | 8.2 | 0.2080 | 0.1996 | **0.1931** |
| RTX 3050 Laptop | 6 GB | fp16 | 10 dB | 4.22 | **0.219** | **4.1** | 0.2080 | 0.1996 | **0.1931** |

Scene for every row: 2×2 MIMO-OFDM, 64 subcarriers, 8 symbols, pilots every 4th
subcarrier, batch 8, 500 training steps.

## Submit your hardware

A row from a GPU this project has never seen is the most useful contribution it
can receive. It takes one run:

```bash
git clone https://github.com/abinivesh-m/edge6g && cd edge6g
pip install -e ".[dev]"
edge6g doctor
python scripts/measure.py --steps 500 --iters 50
```

Then open an [Add your hardware](https://github.com/abinivesh-m/edge6g/issues/new?template=benchmark_report.yml)
issue with the output. A maintainer turns it into a PR with you as co-author.

## Why rows are comparable

- Same scene, same seed, same 500 steps, same median-of-5 timing harness.
- `ms/step` excludes channel generation and training; it is the estimator path.
- `peak MB` is measured on one inference forward, after resetting peak stats.
- Eager latency is launch-bound on Windows (~95 µs/kernel); `ms/graph` is the
  number that reflects arithmetic. Both are reported for exactly that reason.

See [METHODOLOGY.md](METHODOLOGY.md) for the full definition of every column.
