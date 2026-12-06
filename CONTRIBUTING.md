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
- `pytest` and `ruff check .` must pass; CI runs both on 3.10 and 3.11.
- If you change a measurement path, regenerate `results/` with
  `python scripts/measure.py` and update the README table.

## Development

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check .
pytest
```

## Scope

Good additions: new estimators, new channel models, a Sionna adapter, ONNX /
TensorRT export, memory budgeting. Out of scope for now: dashboards, cloud
runners, anything that needs a paid service to reproduce.

## Commit style

Conventional Commits, imperative mood, one logical change per commit. Sign off
with `git commit -s`.
