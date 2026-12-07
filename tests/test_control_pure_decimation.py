"""Unit tests for pure decimation and transition-weight scaling."""

from __future__ import annotations

import networkx as nx
import numpy as np

from tsg.audit.control_common import repo_root, refuse_primary_cache
from tsg.audit.control_pure_decimation import pure_decimate, scale_transition_weights
from tsg.generators.perturbations import downsample_series


def test_pure_decimate_does_not_interpolate_back_to_n() -> None:
    values = np.arange(8, dtype=float)
    coarse = pure_decimate(values, factor=2)
    interpolated = downsample_series(values, factor=2)
    assert coarse.tolist() == [0.0, 2.0, 4.0, 6.0]
    assert interpolated.size == values.size
    assert coarse.size == values.size // 2


def test_scaled_transition_weights_sum_to_one() -> None:
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=2.0)
    graph.add_edge(1, 1, weight=6.0)
    scaled = scale_transition_weights(graph)
    total = sum(data["weight"] for _, _, data in scaled.edges(data=True))
    assert abs(total - 1.0) < 1e-12
    assert graph[0][1]["weight"] == 2.0


def test_output_inside_the_primary_bundle_is_refused() -> None:
    target = repo_root() / "outputs" / "n1500_snr20_bundle" / "controls_final"
    try:
        refuse_primary_cache(target)
    except RuntimeError as exc:
        assert "primary cache" in str(exc)
    else:
        raise AssertionError("primary cache write was accepted")
