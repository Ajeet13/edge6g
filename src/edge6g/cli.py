"""Command line entry point: ``edge6g doctor``, ``edge6g fit`` and ``edge6g bench``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, bench, channel_sionna, doctor, fit, phy


def _csv(text: str, cast):
    return tuple(cast(part) for part in text.split(",") if part.strip())


def cmd_doctor(args: argparse.Namespace) -> int:
    report = doctor.collect()
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(doctor.render(report))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    scene = phy.Scene(n_fft=args.fft, n_sym=args.sym, n_tx=args.tx, n_rx=args.rx)
    rows = bench.sweep(
        scene,
        snrs=_csv(args.snr, float),
        dtypes=_csv(args.dtype, str),
        devices=_csv(args.device, str),
        batch=args.batch,
        eval_batch=args.eval_batch,
        steps=args.steps,
        seed=args.seed,
        iters=args.iters,
        graph=args.graph,
        backend=args.backend,
        cdl=args.cdl,
        onnx=args.onnx,
    )
    out = Path(args.out)
    path = bench.write(rows, out)
    chart = bench.plot(rows, out)

    if args.backend == "sionna":
        print(f"backend     sionna · 3GPP CDL-{args.cdl.upper()} · carrier 3.5 GHz")

    header = (
        f"{'device':<8}{'dtype':<9}{'snr':>5}{'ms/step':>10}{'ms/graph':>10}"
        f"{'ms/onnx':>10}{'peak MB':>10}{'ls':>10}{'mmse':>10}{'neural':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['device']:<8}{row['dtype']:<9}{row['snr_db']:>5.0f}"
            f"{row['ms_step']:>10.2f}{str(row.get('ms_graph') or '-'):>10}"
            f"{str(row.get('ms_onnx') or '-'):>10}"
            f"{str(row['peak_mb'] or '-'):>10}"
            f"{row['ls']:>10.4f}{row['mmse']:>10.4f}"
            f"{(row.get('neural') or float('nan')):>10.4f}"
        )
    providers = {r["onnx_provider"] for r in rows if r.get("onnx_provider")}
    if providers:
        print(f"\nonnx provider  {', '.join(sorted(providers))}")
    print(f"\nresults  {path}")
    if chart:
        print(f"chart    {chart}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    scene = phy.Scene(n_fft=args.fft, n_sym=args.sym, n_tx=args.tx, n_rx=args.rx)
    if args.recommend and not args.budget_mb:
        print("error: --recommend needs --budget-mb", file=sys.stderr)
        return 2
    try:
        report = fit.fit_report(
            scene,
            device=args.device,
            dtype=phy.DTYPES[args.dtype],
            budget_mb=args.budget_mb,
            cap=args.cap,
            recommend=args.recommend,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"device      {report['device']}  ({report['dtype']})")
        print(f"scene       fft={report['n_fft']}  tx={report['n_tx']}  rx={report['n_rx']}")
        print(f"max batch   {report['max_batch']}")
        print(f"peak        {report['peak_mb'] or '-'} MB")
        if report["budget_mb"]:
            print(f"headroom    {report['headroom_pct']}% of {report['budget_mb']:.0f} MB")
        if report["cap_hit"]:
            print(f"note        stopped at the {args.cap} cap; raise --cap to probe further")
        if args.recommend:
            print(f"recommended batch  {report['recommended_batch']}")
            print(f"fit residual  {report['fit_residual_mb']} MB")
            print("note        linear fit; residual grows near allocator granularity")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not args.json:
            print(f"\nwritten     {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge6g",
        description="6G physical-layer simulation on the GPU you already own.",
    )
    parser.add_argument("--version", action="version", version=f"edge6g {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="report GPU, VRAM, CUDA, torch and Sionna")
    p_doctor.add_argument("--json", action="store_true", help="machine-readable output")
    p_doctor.set_defaults(func=cmd_doctor)

    p_bench = sub.add_parser("bench", help="sweep estimators across SNR, dtype and device")
    p_bench.add_argument("--snr", default="0,10,20")
    p_bench.add_argument("--dtype", default="float32")
    p_bench.add_argument("--device", default="cpu")
    p_bench.add_argument("--batch", type=int, default=8)
    p_bench.add_argument("--eval-batch", type=int, default=64)
    p_bench.add_argument("--fft", type=int, default=64)
    p_bench.add_argument("--sym", type=int, default=8)
    p_bench.add_argument("--tx", type=int, default=2)
    p_bench.add_argument("--rx", type=int, default=2)
    p_bench.add_argument(
        "--steps", type=int, default=0, help="train the neural denoiser for N steps"
    )
    p_bench.add_argument("--iters", type=int, default=10)
    p_bench.add_argument(
        "--graph", action="store_true", help="also time CUDA-graph replay (GPU only)"
    )
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument(
        "--backend",
        default="ar",
        choices=("ar", "sionna"),
        help="channel model: dependency-free AR Rayleigh, or 3GPP CDL via Sionna",
    )
    p_bench.add_argument(
        "--cdl",
        default="A",
        choices=("A", "B", "C", "D", "E"),
        help="3GPP CDL profile (only with --backend sionna)",
    )
    p_bench.add_argument(
        "--onnx",
        action="store_true",
        help="also time the estimator through ONNX Runtime (float32 only)",
    )
    p_bench.add_argument("--out", default="results")
    p_bench.set_defaults(func=cmd_bench)
    p_fit = sub.add_parser("fit", help="probe the largest batch that fits in memory")
    p_fit.add_argument("--device", default="cpu")
    p_fit.add_argument("--dtype", default="float32", choices=sorted(phy.DTYPES))
    p_fit.add_argument("--budget-mb", type=float, default=None, help="your VRAM, in MB")
    p_fit.add_argument(
        "--recommend",
        action="store_true",
        help="recommend the largest batch under --budget-mb from the measured memory slope",
    )
    p_fit.add_argument("--cap", type=int, default=8192, help="stop probing above this batch")
    p_fit.add_argument("--fft", type=int, default=64)
    p_fit.add_argument("--sym", type=int, default=8)
    p_fit.add_argument("--tx", type=int, default=2)
    p_fit.add_argument("--rx", type=int, default=2)
    p_fit.add_argument("--json", action="store_true")
    p_fit.add_argument("--out", default=None)
    p_fit.set_defaults(func=cmd_fit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except channel_sionna.SionnaUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
