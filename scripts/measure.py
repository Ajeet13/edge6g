"""Regenerate the numbers in README.md.

Usage:
    python scripts/measure.py                # full run, writes results/
    python scripts/measure.py --steps 100    # faster, less trained
    python scripts/measure.py --onnx         # add the ONNX Runtime column
    python scripts/measure.py --sionna       # add the 3GPP CDL tables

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


def _table(rows: list[dict], onnx: bool) -> None:
    head = "| device | dtype | SNR | ms/step | ms/graph |"
    rule = "|---|---|---|---|---|"
    if onnx:
        head += " ms/onnx |"
        rule += "---|"
    head += " peak MB | LS | MMSE | neural |"
    rule += "---|---|---|---|"
    print(head)
    print(rule)
    for row in rows:
        line = (
            f"| {row['device']} | {row['dtype']} | {row['snr_db']:.0f} dB | "
            f"{row['ms_step']} | {row.get('ms_graph') or '-'} |"
        )
        if onnx:
            line += f" {row.get('ms_onnx') or '-'} |"
        line += (
            f" {row['peak_mb'] or '-'} | {row['ls']:.4f} | {row['mmse']:.4f} | "
            f"{row.get('neural', float('nan')):.4f} |"
        )
        print(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--fft", type=int, default=64)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--onnx", action="store_true", help="add the ONNX column")
    parser.add_argument("--sionna", action="store_true", help="add 3GPP CDL tables")
    parser.add_argument("--cdl", default="A,C", help="comma-separated CDL profiles")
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
        onnx=args.onnx,
    )
    all_rows = list(rows)

    cdl_rows: list[dict] = []
    if args.sionna:
        cdl_devices = tuple(d for d in devices if d.startswith("cuda")) or ("cpu",)
        for profile in [p.strip().upper() for p in args.cdl.split(",") if p.strip()]:
            cdl_rows += bench.sweep(
                scene,
                snrs=(0.0, 10.0, 20.0),
                dtypes=("float32", "float16"),
                devices=cdl_devices,
                batch=args.batch,
                eval_batch=args.eval_batch,
                steps=args.steps,
                iters=args.iters,
                graph=True,
                backend="sionna",
                cdl=profile,
            )
        all_rows += cdl_rows

    payload_path = bench.write(all_rows, out)
    chart = bench.plot(rows, out)
    (out / "fit.json").write_text(json.dumps(fit_rows, indent=2), encoding="utf-8")
    if cdl_rows:
        (out / "cdl.json").write_text(json.dumps(cdl_rows, indent=2), encoding="utf-8")

    print("\n<!-- fit -->")
    print("| device | dtype | max batch | peak MB | headroom |")
    print("|---|---|---|---|---|")
    for row in fit_rows:
        print(
            f"| {row['device']} | {row['dtype']} | {row['max_batch']} | "
            f"{row['peak_mb'] or '-'} | {row['headroom_pct'] or '-'}% |"
        )

    print("\n<!-- bench -->")
    _table(rows, args.onnx)

    for profile in sorted({r["cdl"] for r in cdl_rows if r.get("cdl")}):
        print(f"\n<!-- cdl-{profile.lower()} -->")
        _table([r for r in cdl_rows if r["cdl"] == profile], False)

    print(f"\nwrote {payload_path}")
    if chart:
        print(f"wrote {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
