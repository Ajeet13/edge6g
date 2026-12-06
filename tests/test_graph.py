from __future__ import annotations

import pytest
import torch

from edge6g import graph


def test_graph_requires_cuda():
    sample = torch.zeros(4)
    with pytest.raises(graph.GraphUnavailable):
        graph.capture(lambda x: x + 1.0, sample)


def test_replay_latency_requires_cuda():
    sample = torch.zeros(4)
    with pytest.raises(graph.GraphUnavailable):
        graph.replay_latency(lambda x: x + 1.0, sample)
