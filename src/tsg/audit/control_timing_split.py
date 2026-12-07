"""Split graph construction from the 16-descriptor extraction at N=1500.

The protocol matches the published Pareto clock: one realization per regime
(realization 0), a discarded warm-up, and series generation outside the
clock. Run this control alone. Concurrent jobs change the standard deviation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsg.audit.config import AuditConfig
from tsg.audit.control_common import (
    PAPER_REGIMES,
    TIMING_TABLE,
    refuse_primary_cache,
    write_control_html,
)
from tsg.audit.ensemble import (
    _prepare_series_for_method,
    load_generator_suite_config,
    realization_seed,
)
from tsg.audit.features import METHOD_TO_FAMILY
from tsg.audit.pareto import mean_and_sample_std
from tsg.descriptors.config import DescriptorConfig
from tsg.descriptors.pipeline import DescriptorPipeline
from tsg.generators.registry import REGIME_LABELS, build_generator
from tsg.graphs.config import TS2GSuiteConfig
from tsg.graphs.registry import METHOD_IDS, build_transformers

logger = logging.getLogger(__name__)

FAMILY_METHODS: dict[str, tuple[str, ...]] = {
    "visibility": ("NVG", "HVG"),
    "proximity": ("RN", "kNN"),
    "transition": ("STN", "OPN"),
    "similarity": ("Correlation", "Segment"),
}


def split_percent(build_ms: float, descriptor_ms: float) -> tuple[float, float]:
    """Return construction and descriptor percentages of their sum."""
    total = float(build_ms) + float(descriptor_ms)
    if total <= 0.0 or not np.isfinite(total):
        return float("nan"), float("nan")
    return 100.0 * float(build_ms) / total, 100.0 * float(descriptor_ms) / total


@dataclass(frozen=True)
class TimingSplitConfig:
    """Configuration for the isolated timing split."""

    output_dir: Path
    n_steps: int = 1500
    seed: int = 42
    published_timing: Path = TIMING_TABLE


class TimingSplitControl:
    """Time construction and descriptors separately for eight methods."""

    def __init__(self, config: TimingSplitConfig) -> None:
        self.config = config

    def run(self) -> pd.DataFrame:
        """Write per-method and per-family clocks, including the Table 5 gap."""
        output = refuse_primary_cache(self.config.output_dir)
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        per_series = self._measure()
        per_series.to_csv(tables / "timing_per_series.csv", index=False)
        summary = _summarize(per_series, self.config.published_timing, self.config.n_steps)
        summary.to_csv(tables / "timing_split_summary.csv", index=False)
        figure = _figure(summary)
        figure_path = output / "figures" / "timing_split.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=150)
        png = figure_path.read_bytes()
        plt.close(figure)
        families = summary.loc[summary["level"] == "family"]
        notes = [
            "Clock covers transform() and the 16 descriptors. Series generation is excluded. "
            "Visibility is NVG+HVG, matching Table 5; dHVG is not in that total.",
        ]
        for _, row in families.iterrows():
            notes.append(
                f"{row['name']}: build {row['build_ms_mean']:.1f} ms "
                f"({row['build_percent']:.1f}%), descriptors {row['descriptor_ms_mean']:.1f} ms "
                f"({row['descriptor_percent']:.1f}%), total {row['total_ms_mean']:.1f} ms "
                f"versus published {row['published_ms_mean']:.1f} ms "
                f"(deviation {row['deviation_ms']:+.1f} ms, {row['deviation_percent']:+.1f}%)."
            )
        write_control_html(
            output / "report.html",
            title="Construction versus descriptor time at N=1500",
            paragraphs=notes,
            tables={"Family split": families, "Methods": summary.loc[summary["level"] == "method"]},
            figure_png=png,
            slug="timing_split",
        )
        return summary

    def _measure(self) -> pd.DataFrame:
        audit = AuditConfig(
            n_steps=self.config.n_steps,
            seed=self.config.seed,
            n_realizations=1,
            brownian_mode="levels",
            methods=METHOD_IDS,
            regimes=PAPER_REGIMES,
        )
        generator_config = load_generator_suite_config()
        transformers = {
            item.method: item
            for item in build_transformers(TS2GSuiteConfig(methods=METHOD_IDS))
        }
        pipeline = DescriptorPipeline(config=DescriptorConfig())
        warmup = _generate("white_noise", 200, self.config.seed, generator_config)
        for method in METHOD_IDS:
            _time_method(warmup, "white_noise", method, transformers, pipeline, audit)
        logger.info("Discarded timing warm-up")
        rows: list[dict[str, object]] = []
        for dataset_id in PAPER_REGIMES:
            seed = realization_seed(self.config.seed, dataset_id, 0)
            values = _generate(dataset_id, self.config.n_steps, seed, generator_config)
            for method in METHOD_IDS:
                build_ms, descriptor_ms = _time_method(
                    values, dataset_id, method, transformers, pipeline, audit
                )
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "method": method,
                        "family": METHOD_TO_FAMILY[method],
                        "build_ms": build_ms,
                        "descriptor_ms": descriptor_ms,
                        "total_ms": build_ms + descriptor_ms,
                    }
                )
            logger.info("Timed %s", dataset_id)
        return pd.DataFrame(rows)


def _generate(dataset_id: str, n_steps: int, seed: int, generator_config) -> np.ndarray:
    config = replace(
        generator_config,
        global_params=replace(
            generator_config.global_params,
            n_steps=n_steps,
            seed=seed,
            n_samples=1,
        ),
    )
    series = build_generator(dataset_id, config).generate(n_steps, seed=seed)
    return np.asarray(series.values, dtype=float)


def _time_method(values, dataset_id, method, transformers, pipeline, audit) -> tuple[float, float]:
    prepared = _prepare_series_for_method(values, dataset_id, method, audit)
    started = time.perf_counter()
    graph = transformers[method].transform(
        prepared, dataset_id, regime=REGIME_LABELS[dataset_id]
    )
    build_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    pipeline.compute(
        graph.graph,
        dataset_id=dataset_id,
        method=method,
        regime=REGIME_LABELS[dataset_id],
        family=graph.family,
    )
    descriptor_ms = (time.perf_counter() - started) * 1000.0
    return build_ms, descriptor_ms


def _summarize(per_series: pd.DataFrame, published_path: Path, n_steps: int) -> pd.DataFrame:
    published = pd.read_csv(published_path)
    published = published.loc[published["n_steps"] == n_steps]
    rows: list[dict[str, object]] = []
    for method, block in per_series.groupby("method", sort=False):
        rows.append(_stats_row("method", str(method), block, published=None))
    for family, methods in FAMILY_METHODS.items():
        grouped = (
            per_series.loc[per_series["method"].isin(methods)]
            .groupby("dataset_id", sort=False)[["build_ms", "descriptor_ms", "total_ms"]]
            .sum()
        )
        hit = published.loc[published["family"] == family]
        published_mean = float(hit["time_ms_mean"].iloc[0]) if not hit.empty else float("nan")
        rows.append(_stats_row("family", family, grouped, published=published_mean))
    return pd.DataFrame(rows)


def _stats_row(level: str, name: str, block: pd.DataFrame, published: float | None) -> dict[str, object]:
    build_mean, build_std = mean_and_sample_std(block["build_ms"].to_numpy(dtype=float))
    desc_mean, desc_std = mean_and_sample_std(block["descriptor_ms"].to_numpy(dtype=float))
    total_mean, total_std = mean_and_sample_std(block["total_ms"].to_numpy(dtype=float))
    build_pct, desc_pct = split_percent(build_mean, desc_mean)
    published_mean = float("nan") if published is None else float(published)
    deviation = total_mean - published_mean
    deviation_pct = (
        100.0 * deviation / published_mean
        if np.isfinite(published_mean) and published_mean != 0.0
        else float("nan")
    )
    return {
        "level": level,
        "name": name,
        "build_ms_mean": build_mean,
        "build_ms_std": build_std,
        "descriptor_ms_mean": desc_mean,
        "descriptor_ms_std": desc_std,
        "total_ms_mean": total_mean,
        "total_ms_std": total_std,
        "build_percent": build_pct,
        "descriptor_percent": desc_pct,
        "published_ms_mean": published_mean,
        "deviation_ms": deviation,
        "deviation_percent": deviation_pct,
    }


def _figure(summary: pd.DataFrame) -> plt.Figure:
    families = summary.loc[summary["level"] == "family"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = np.arange(len(families))
    ax.bar(x, families["build_ms_mean"], label="Construction", color="#4c78a8")
    ax.bar(
        x,
        families["descriptor_ms_mean"],
        bottom=families["build_ms_mean"],
        label="16 descriptors",
        color="#f28e2b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(families["name"])
    ax.set_ylabel("ms per series")
    ax.set_title("N=1500 family time")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
