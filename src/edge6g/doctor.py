"""Answer the only question that matters before you run anything: what fits?"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class Gpu:
    name: str
    vram_gb: float
    driver: str
    compute_cap: str


@dataclass
class Report:
    python: str
    platform: str
    torch: str | None
    torch_cuda: bool
    cuda_version: str | None
    sionna: str | None
    gpu: Gpu | None
    presets: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "python": self.python,
            "platform": self.platform,
            "torch": self.torch,
            "torch_cuda": self.torch_cuda,
            "cuda_version": self.cuda_version,
            "sionna": self.sionna,
            "gpu": None if self.gpu is None else self.gpu.__dict__,
            "presets": self.presets,
        }


def _nvidia_smi() -> Gpu | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    query = "name,memory.total,driver_version,compute_cap"
    try:
        raw = subprocess.check_output(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = raw.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 4:
        return None
    try:
        vram = float(parts[1]) / 1024.0
    except ValueError:
        return None
    return Gpu(name=parts[0], vram_gb=round(vram, 1), driver=parts[2], compute_cap=parts[3])


def presets_for(vram_gb: float) -> list[dict]:
    """Conservative starting points for a given memory budget.

    These are heuristics, not measurements — they exist so a first run does not
    OOM. The real ceiling on *your* card and scene comes from ``edge6g fit``,
    which probes it directly.
    """

    tiers = [
        (4.0, {"batch": 4, "dtype": "float16", "n_fft": 64}),
        (6.0, {"batch": 16, "dtype": "float16", "n_fft": 256}),
        (8.0, {"batch": 32, "dtype": "float32", "n_fft": 256}),
        (12.0, {"batch": 64, "dtype": "float32", "n_fft": 512}),
        (24.0, {"batch": 128, "dtype": "float32", "n_fft": 512}),
    ]
    out = []
    for ceiling, cfg in tiers:
        if vram_gb <= ceiling:
            out.append({"vram_gb": ceiling, **cfg})
            break
    if not out:
        out.append({"vram_gb": vram_gb, "batch": 2, "dtype": "float16", "n_fft": 64})
    return out


def collect() -> Report:
    torch_version = cuda_version = None
    torch_cuda = False
    try:
        import torch

        torch_version = torch.__version__
        torch_cuda = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
    except ImportError:
        pass

    sionna_version = None
    try:
        import sionna

        sionna_version = getattr(sionna, "__version__", "unknown")
    except ImportError:
        pass

    gpu = _nvidia_smi()
    return Report(
        python=sys.version.split()[0],
        platform=platform.platform(),
        torch=torch_version,
        torch_cuda=torch_cuda,
        cuda_version=cuda_version,
        sionna=sionna_version,
        gpu=gpu,
        presets=presets_for(gpu.vram_gb) if gpu else [],
    )


def render(report: Report) -> str:
    lines = [
        f"python      {report.python}  ({report.platform})",
        f"torch       {report.torch or 'not installed'}"
        + ("  [CUDA]" if report.torch_cuda else "  [CPU only]"),
        f"cuda        {report.cuda_version or '-'}",
        f"sionna      {report.sionna or 'not installed'}",
    ]
    if report.gpu is None:
        lines.append("gpu         none detected — benchmarks will run on CPU")
    else:
        g = report.gpu
        lines.append(
            f"gpu         {g.name}  {g.vram_gb:.1f} GB  sm_{g.compute_cap.replace('.', '')}"
            f"  driver {g.driver}"
        )
        for preset in report.presets:
            lines.append(
                f"preset      batch={preset['batch']}  {preset['dtype']}"
                f"  fft={preset['n_fft']}  (fits {preset['vram_gb']:.0f} GB)"
            )
    if report.torch and not report.torch_cuda:
        lines.append("")
        lines.append("warning     torch is CPU-only; install a CUDA build before benchmarking")
    return "\n".join(lines)
