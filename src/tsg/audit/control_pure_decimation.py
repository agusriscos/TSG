"""Pure factor-2 decimation for the RQ4 invariance protocol.

The published downsample keeps length ``N`` by linear interpolation. This
control keeps every second sample and stops at length ``N/2``. STN and OPN
are also scored after dividing the transition weights by their total sum,
so combinatorial Laplacian eigenvalues are not forced to track the raw count.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tsg.audit.classification import _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.control_common import (
    DOWNSAMPLE_DELTA,
    DOWNSAMPLE_DRIFT,
    PAPER_REGIMES,
    refuse_primary_cache,
    write_control_html,
)
from tsg.audit.ensemble import (
    _prepare_series_for_method,
    load_generator_suite_config,
    realization_seed,
)
from tsg.audit.features import (
    METHOD_TO_FAMILY,
    SPECTRAL_DESCRIPTOR_IDS,
    TOPOLOGICAL_DESCRIPTOR_IDS,
    matrix_to_feature_row,
)
from tsg.audit.health import diagnose_and_clean
from tsg.audit.invariance import _normalized_descriptor_error, _ood_macro_f1
from tsg.descriptors.config import DescriptorConfig
from tsg.descriptors.pipeline import DescriptorPipeline, results_to_matrix
from tsg.generators.registry import REGIME_LABELS, build_generator
from tsg.graphs.config import TS2GSuiteConfig
from tsg.graphs.registry import METHOD_IDS, build_transformers

logger = logging.getLogger(__name__)


def pure_decimate(values: NDArray[np.floating], *, factor: int = 2) -> NDArray[np.floating]:
    """Retain every ``factor``-th sample. No interpolation."""
    if factor < 2:
        raise ValueError(f"factor must be >= 2, got {factor}")
    return np.asarray(values, dtype=float).ravel()[::factor].copy()


def scale_transition_weights(graph: nx.Graph) -> nx.Graph:
    """Divide every edge weight by the sum of the weights.

    Parameters
    ----------
    graph
        STN or OPN transition graph. The returned graph is a copy.
    """
    scaled = graph.copy()
    total = 0.0
    for _u, _v, data in scaled.edges(data=True):
        total += float(data.get("weight", 1.0))
    if total <= 0.0:
        return scaled
    for _u, _v, data in scaled.edges(data=True):
        data["weight"] = float(data.get("weight", 1.0)) / total
    return scaled


@dataclass(frozen=True)
class PureDecimationConfig:
    """Configuration for the pure-decimation control."""

    output_dir: Path
    n_steps: int = 1500
    n_realizations: int = 20
    seed: int = 42
    factor: int = 2


class PureDecimationControl:
    """Compare pure decimation with the published interpolated downsample."""

    def __init__(self, config: PureDecimationConfig) -> None:
        self.config = config

    def run(self) -> pd.DataFrame:
        """Write the method table, the STN/OPN block table, and the HTML report."""
        output = refuse_primary_cache(self.config.output_dir)
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        audit = AuditConfig(
            n_steps=self.config.n_steps,
            n_realizations=self.config.n_realizations,
            seed=self.config.seed,
            n_folds=5,
            brownian_mode="levels",
            methods=METHOD_IDS,
            regimes=PAPER_REGIMES,
            variance_eps=1e-12,
        )
        raw_records, norm_records = self._extract(audit)
        with (tables / "records_raw.pkl").open("wb") as handle:
            pickle.dump(raw_records, handle)
        with (tables / "records_norm.pkl").open("wb") as handle:
            pickle.dump(norm_records, handle)
        comparison = self._method_table(raw_records, audit)
        auxiliary = self._block_table(raw_records, norm_records, audit)
        comparison.to_csv(tables / "pure_decimation_vs_interp.csv", index=False)
        auxiliary.to_csv(tables / "transition_weight_blocks.csv", index=False)
        figure = _figure(comparison)
        figure_path = output / "figures" / "pure_vs_interp_delta_f1.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=150)
        png = figure_path.read_bytes()
        plt.close(figure)
        opn = comparison.loc[comparison["method"] == "OPN"]
        opn_note = "OPN row missing"
        if not opn.empty:
            row = opn.iloc[0]
            opn_note = (
                f"OPN RF Delta Macro-F1 is {row['delta_f1_rf_pure']:.3f} under pure "
                f"decimation and {row['delta_f1_rf_interp']:.3f} under the published "
                "decimation-plus-interpolation."
            )
        write_control_html(
            output / "report.html",
            title="Pure decimation versus decimation plus interpolation",
            paragraphs=[
                "Pure decimation keeps length N/2. The published column is read "
                "from the primary bundle and is not recomputed.",
                opn_note,
                "STN and OPN blocks separate spectral descriptors from "
                "topological and directional descriptors, on raw counts and on "
                "weights divided by the total transition sum.",
            ],
            tables={"Methods": comparison, "STN and OPN blocks": auxiliary},
            figure_png=png,
            slug="pure_decimation",
        )
        logger.info("%s", opn_note)
        return comparison

    def _extract(self, audit: AuditConfig) -> tuple[list[dict], list[dict]]:
        generator_config = load_generator_suite_config()
        transformers = {
            item.method: item
            for item in build_transformers(TS2GSuiteConfig(methods=METHOD_IDS))
        }
        pipeline = DescriptorPipeline(config=DescriptorConfig())
        raw_records: list[dict] = []
        norm_records: list[dict] = []
        for dataset_id in PAPER_REGIMES:
            for realization in range(self.config.n_realizations):
                seed = realization_seed(self.config.seed, dataset_id, realization)
                config = replace(
                    generator_config,
                    global_params=replace(
                        generator_config.global_params,
                        n_steps=self.config.n_steps,
                        seed=seed,
                        n_samples=1,
                    ),
                )
                series = build_generator(dataset_id, config).generate(
                    self.config.n_steps, seed=seed
                )
                clean = np.asarray(series.values, dtype=float).ravel()
                coarse = pure_decimate(clean, factor=self.config.factor)
                if coarse.size != self.config.n_steps // self.config.factor:
                    raise RuntimeError(
                        f"{dataset_id} r={realization} decimated length {coarse.size}"
                    )
                for kind, values in (("original", clean), ("pure_decimation", coarse)):
                    raw_records.append(
                        _record(
                            values,
                            dataset_id=dataset_id,
                            realization=realization,
                            seed=seed,
                            kind=kind,
                            methods=METHOD_IDS,
                            transformers=transformers,
                            pipeline=pipeline,
                            audit=audit,
                            scale_transition=False,
                        )
                    )
                    norm_records.append(
                        _record(
                            values,
                            dataset_id=dataset_id,
                            realization=realization,
                            seed=seed,
                            kind=kind,
                            methods=("STN", "OPN"),
                            transformers=transformers,
                            pipeline=pipeline,
                            audit=audit,
                            scale_transition=True,
                        )
                    )
            logger.info("Pure decimation finished regime %s", dataset_id)
        return raw_records, norm_records

    def _method_table(self, records: list[dict], audit: AuditConfig) -> pd.DataFrame:
        original, perturbed, y = _paired_frames(records, METHOD_IDS)
        metrics = _score_views(original, perturbed, y, audit, methods=METHOD_IDS)
        published_delta = pd.read_csv(DOWNSAMPLE_DELTA)
        published_delta = published_delta.loc[published_delta["transform"] == "downsample"]
        published_drift = pd.read_csv(DOWNSAMPLE_DRIFT)
        published_drift = published_drift.loc[published_drift["transform"] == "downsample"]
        rows: list[dict[str, object]] = []
        for method in METHOD_IDS:
            block = metrics.loc[metrics["view"] == method]
            row: dict[str, object] = {
                "method": method,
                "family": METHOD_TO_FAMILY[method],
                "n_clean": self.config.n_steps,
                "n_decimated": self.config.n_steps // self.config.factor,
                "drift_pure": float(block["drift"].iloc[0]),
            }
            for model, column in (
                ("random_forest", "delta_f1_rf_pure"),
                ("logistic", "delta_f1_lr_pure"),
            ):
                hit = block.loc[block["model"] == model]
                row[column] = float(hit["delta_f1"].iloc[0]) if not hit.empty else float("nan")
            for model, column in (
                ("random_forest", "delta_f1_rf_interp"),
                ("logistic", "delta_f1_lr_interp"),
            ):
                hit = published_delta.loc[
                    (published_delta["method"] == method) & (published_delta["model"] == model)
                ]
                row[column] = float(hit["delta_f1"].iloc[0]) if not hit.empty else float("nan")
            drift_hit = published_drift.loc[published_drift["method"] == method]
            row["drift_interp"] = (
                float(drift_hit["normalized_error_median"].iloc[0])
                if not drift_hit.empty
                else float("nan")
            )
            rows.append(row)
        return pd.DataFrame(rows)

    def _block_table(
        self,
        raw_records: list[dict],
        norm_records: list[dict],
        audit: AuditConfig,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for weight_mode, records in (("raw", raw_records), ("sum_normalized", norm_records)):
            methods = METHOD_IDS if weight_mode == "raw" else ("STN", "OPN")
            original, perturbed, y = _paired_frames(records, methods)
            for method in ("STN", "OPN"):
                for block_name, descriptors in (
                    ("spectral", SPECTRAL_DESCRIPTOR_IDS),
                    ("topo_directional", TOPOLOGICAL_DESCRIPTOR_IDS),
                ):
                    columns = [
                        name
                        for name in original.columns
                        if f"__{method}__" in name
                        and name.rsplit("__", 1)[-1] in descriptors
                    ]
                    if not columns:
                        continue
                    mask = np.asarray(original.columns.isin(columns), dtype=bool)
                    drift = _normalized_descriptor_error(original, perturbed, mask)
                    shared = _shared_clean(original.loc[:, columns], perturbed.loc[:, columns], audit)
                    for model_name, model in _make_models(audit.seed, rf_n_jobs=1).items():
                        scored = _ood_macro_f1(
                            shared[0],
                            shared[1],
                            y,
                            audit=audit,
                            model=model,
                        )
                        rows.append(
                            {
                                "method": method,
                                "weight_mode": weight_mode,
                                "block": block_name,
                                "model": model_name,
                                "n_features": int(shared[0].shape[1]),
                                "drift": float(drift["normalized_error_median"]),
                                "delta_f1": float(scored["delta_f1"]),
                            }
                        )
                rows.append(_spectral_scale_row(original, perturbed, method, weight_mode))
        return pd.DataFrame(rows)


def _record(
    values: NDArray[np.floating],
    *,
    dataset_id: str,
    realization: int,
    seed: int,
    kind: str,
    methods: tuple[str, ...],
    transformers: dict,
    pipeline: DescriptorPipeline,
    audit: AuditConfig,
    scale_transition: bool,
) -> dict:
    results = []
    for method in methods:
        prepared = _prepare_series_for_method(values, dataset_id, method, audit)
        graph = transformers[method].transform(
            prepared, dataset_id, regime=REGIME_LABELS[dataset_id]
        )
        target = graph.graph
        if scale_transition and method in {"STN", "OPN"}:
            target = scale_transition_weights(target)
        results.append(
            pipeline.compute(
                target,
                dataset_id=dataset_id,
                method=method,
                regime=REGIME_LABELS[dataset_id],
                family=graph.family,
            )
        )
    matrix = results_to_matrix(results, method_order=methods)
    return {
        "dataset_id": dataset_id,
        "realization": realization,
        "seed": seed,
        "transform": kind,
        "matrix": matrix,
    }


def _paired_frames(
    records: list[dict], methods: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    def _frame(kind: str) -> pd.DataFrame:
        rows = []
        labels = []
        order = []
        for rec in records:
            if rec["transform"] != kind:
                continue
            rows.append(matrix_to_feature_row(rec["matrix"], methods=methods))
            labels.append(rec["dataset_id"])
            order.append((rec["dataset_id"], rec["realization"]))
        frame = pd.DataFrame(rows)
        frame["_key"] = order
        frame["_label"] = labels
        return frame.sort_values("_key").reset_index(drop=True)

    original = _frame("original")
    perturbed = _frame("pure_decimation")
    if original["_key"].tolist() != perturbed["_key"].tolist():
        raise RuntimeError("Clean and decimated rows are not paired")
    y = pd.Series(original["_label"].tolist(), name="regime")
    drop = ["_key", "_label"]
    return original.drop(columns=drop), perturbed.drop(columns=drop), y


def _shared_clean(
    original: pd.DataFrame, perturbed: pd.DataFrame, audit: AuditConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    health_o = diagnose_and_clean(original, audit)
    health_p = diagnose_and_clean(perturbed, audit)
    shared = [c for c in health_o.x_clean.columns if c in set(health_p.x_clean.columns)]
    return health_o.x_clean.loc[:, shared], health_p.x_clean.loc[:, shared]


def _score_views(
    original: pd.DataFrame,
    perturbed: pd.DataFrame,
    y: pd.Series,
    audit: AuditConfig,
    *,
    methods: tuple[str, ...],
) -> pd.DataFrame:
    health_o, health_p = _shared_clean(original, perturbed, audit)
    rows: list[dict[str, object]] = []
    models = _make_models(audit.seed, rf_n_jobs=1)
    for method in methods:
        columns = [c for c in health_o.columns if f"__{method}__" in c]
        if not columns:
            continue
        mask = np.asarray(health_o.columns.isin(columns), dtype=bool)
        drift = _normalized_descriptor_error(health_o, health_p, mask)
        xo = health_o.loc[:, columns]
        xp = health_p.loc[:, columns]
        for model_name, model in models.items():
            scored = _ood_macro_f1(xo, xp, y, audit=audit, model=model)
            rows.append(
                {
                    "view": method,
                    "model": model_name,
                    "drift": float(drift["normalized_error_median"]),
                    "delta_f1": float(scored["delta_f1"]),
                }
            )
    return pd.DataFrame(rows)


def _spectral_scale_row(
    original: pd.DataFrame,
    perturbed: pd.DataFrame,
    method: str,
    weight_mode: str,
) -> dict[str, object]:
    column = f"{METHOD_TO_FAMILY[method]}__{method}__lambda_max"
    if column not in original.columns or column not in perturbed.columns:
        ratio = float("nan")
    else:
        base = original[column].to_numpy(dtype=float)
        other = perturbed[column].to_numpy(dtype=float)
        valid = np.isfinite(base) & np.isfinite(other) & (np.abs(base) > 1e-12)
        ratio = float(np.median(other[valid] / base[valid])) if np.any(valid) else float("nan")
    return {
        "method": method,
        "weight_mode": weight_mode,
        "block": "lambda_max_scale",
        "model": "",
        "n_features": 1,
        "drift": ratio,
        "delta_f1": float("nan"),
    }


def _figure(comparison: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    x = np.arange(len(comparison))
    ax.bar(x - 0.15, comparison["delta_f1_rf_pure"], width=0.3, label="Pure N/2", color="#4c78a8")
    ax.bar(
        x + 0.15,
        comparison["delta_f1_rf_interp"],
        width=0.3,
        label="Decimation + interp.",
        color="#f28e2b",
    )
    ax.axhline(0.0, color="#888", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["method"], rotation=30)
    ax.set_ylabel(r"RF $\Delta$ Macro-F1")
    ax.set_title("Out-of-distribution drop")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
