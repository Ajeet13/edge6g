# Contributing

Thanks for looking. This project is small on purpose: one measurement harness
that must stay honest. Three rules matter more than style.

## 1. Never report a number without its cost

Every benchmark row carries accuracy **and** `ms_step` **and** `peak_mb`. A PR
that adds an estimator must add it to `phy.evaluate` so the sweep picks it up,
not as a standalone script that prints NMSE alone.

## 2. Do not let a fast path lie

If a dtype or device is unsupported, skip it and say why. Silent fallbacks
(e.g. fp16 silently running fp32 kernels) are the exact failure mode this tool
exists to expose. `bench.sweep` skips CPU fp16 with an explicit comment; follow
that pattern.

## 3. Reproducibility is a feature

- Seeded: every stochastic call takes a `seed` or a `torch.Generator`.
- No downloads at import time.
- `ruff check .` and `pytest` must pass; CI runs both on 3.10, 3.11 and 3.12.
- If you change a measurement path, regenerate `results/` with
  `python scripts/measure.py` and update the README table.

---

## The easiest way to contribute: add your hardware

A measured row from a GPU the project has never seen is more valuable than most
code changes. It takes one command run.

```bash
git clone https://github.com/abinivesh-m/edge6g && cd edge6g
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on Unix
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -e ".[dev]"
edge6g doctor
python scripts/measure.py --steps 500 --iters 50
```

Open an [Add your hardware](https://github.com/abinivesh-m/edge6g/issues/new?template=benchmark_report.yml)
issue with the output. You do not need to write the PR — a maintainer will, with
you as co-author.

## Development

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install              # ruff on every commit
ruff check .
pytest --cov=edge6g --cov-report=term-missing
```

Useful optional extras:

```bash
pip install -e ".[sionna]"      # enables the Sionna field in `edge6g doctor`
pip install -e ".[onnx]"        # for the ONNX export work in #1
```

## Picking something to work on

Issues labelled [`good first issue`](https://github.com/abinivesh-m/edge6g/labels/good%20first%20issue)
are scoped to one file and one command to verify. The current entry points:

| issue | scope | touches |
|---|---|---|
| [#1](https://github.com/abinivesh-m/edge6g/issues/1) | ONNX Runtime latency column | `bench.py`, `cli.py` |
| [#2](https://github.com/abinivesh-m/edge6g/issues/2) | Sionna 3GPP CDL backend | new `channel_sionna.py` |
| [#3](https://github.com/abinivesh-m/edge6g/issues/3) | NVTX + profiler summary | new `profile.py` |
| [#4](https://github.com/abinivesh-m/edge6g/issues/4) | 2×4 and 4×4 MIMO | `phy.py` |
| [#5](https://github.com/abinivesh-m/edge6g/issues/5) | memory-per-sample slope | `fit.py` |

Comment on the issue before starting so two people do not build the same thing.

## Scope

Good additions: new estimators, new channel models, a Sionna adapter, ONNX /
TensorRT export, memory budgeting, more hardware rows. Out of scope for now:
dashboards, cloud runners, anything that needs a paid service to reproduce.

## Commit style

Conventional Commits, imperative mood, one logical change per commit. Sign off
with `git commit -s` (DCO). Example:

```
feat(bench): report ONNX Runtime latency beside eager and graph

Closes #1
Signed-off-by: Your Name <you@example.com>
```

## Review

Every measurement-affecting PR needs evidence: the exact command and the row it
produced. The PR template asks for it. A PR that changes a number without
regenerating `results/` will be asked to regenerate it.
