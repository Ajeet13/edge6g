"""Eager vs CUDA-graph latency, for workloads that are launch-bound.

On Windows the driver charges roughly 0.1 ms per kernel launch, so a "tiny"
estimator made of twenty small ops spends most of its time waiting on the CPU,
not the GPU. That is a real deployment problem for edge inference, and a CUDA
graph is the standard fix: capture the sequence once, replay it as one launch.

This module measures the gap instead of asserting it.
"""

from __future__ import annotations

import time

import torch


class GraphUnavailable(RuntimeError):
    """Raised when graph capture cannot be attempted on this device."""


def _require_cuda(device: str) -> None:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise GraphUnavailable("CUDA graphs need a CUDA device")


def capture(fn, sample: torch.Tensor) -> torch.cuda.CUDAGraph:
    """Capture ``fn`` applied to a static copy of ``sample``."""

    _require_cuda(str(sample.device))
    static_in = sample.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):  # warm every lazy init before capture
            fn(static_in)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(static_in)
    torch.cuda.synchronize()
    return graph


def replay_latency(fn, sample: torch.Tensor, *, iters: int = 200) -> float:
    """Median-of-repeats replay latency in ms, excluding capture cost."""

    graph = capture(fn, sample)
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()

    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(iters):
            graph.replay()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) / iters * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]
