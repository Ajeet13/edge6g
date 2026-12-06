"""Regenerate the numbers in README.md.

Usage:
    python scripts/measure.py                # full run, writes results/
    python scripts/measure.py --steps 100    # faster, less trained

The point of this script is that the README table is not hand-typed: it is
emitted by the same code path a reader can run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from edge6g import bench, fit, phy

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--fft", type=int, default=64)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()

    out = Path(args.out)
    scene = phy.Scene(n_fft=args.fft)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    fit_rows = []
    for device in devices:
        for name in ("float32", "float16"):
            if device == "cpu" and name == "float16":
                continue
            budget = None
            if device.startswith("cuda"):
                budget = torch.cuda.get_device_properties(0).total_memory / 2**20
            fit_rows.append(
                fit.fit_report(
                    scene,
                    device=device,
                    dtype=phy.DTYPES[name],
                    budget_mb=budget,
                )
            )

    rows = bench.sweep(
        scene,
        snrs=(0.0, 10.0, 20.0),
        dtypes=("float32", "float16"),
        devices=tuple(devices),
        batch=args.batch,
        eval_batch=args.eval_batch,
        steps=args.steps,
        iters=args.iters,
        graph=True,
    )
    payload_path = bench.write(rows, out)
    chart = bench.plot(rows, out)
    (out / "fit.json").write_text(json.dumps(fit_rows, indent=2), encoding="utf-8")

    print("\n<!-- fit -->")
    print("| device | dtype | max batch | peak MB | headroom |")
    print("|---|---|---|---|---|")
    for row in fit_rows:
        print(
            f"| {row['device']} | {row['dtype']} | {row['max_batch']} | "
            f"{row['peak_mb'] or '-'} | {row['headroom_pct'] or '-'}% |"
        )

    print("\n<!-- bench -->")
    print("| device | dtype | SNR | ms/step | ms/graph | peak MB | LS | MMSE | neural |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['device']} | {row['dtype']} | {row['snr_db']:.0f} dB | "
            f"{row['ms_step']} | {row.get('ms_graph') or '-'} | {row['peak_mb'] or '-'} | "
            f"{row['ls']:.4f} | {row['mmse']:.4f} | "
            f"{row.get('neural', float('nan')):.4f} |"
        )

    print(f"\nwrote {payload_path}")
    if chart:
        print(f"wrote {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
