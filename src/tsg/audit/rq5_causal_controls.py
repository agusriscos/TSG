"""Causal controls for the RQ5 topological-versus-spectral claim.

The published RQ5 grid is rebuilt with the same seeds, stratified folds and
unsupervised sanitization as :class:`~tsg.audit.phase_maps.PhaseMapsAuditPipeline`.
Three controls then ask whether the spectral gap is an artifact of descriptor
cardinality, whether it is confined to thresholded graphs, and whether the
absolute correlation threshold sits above the noise-attenuation bound.

Feature matrices are cached per cell. Later masks only slice those matrices.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import time
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tsg.audit.artifacts import (
    atomic_write_json,
    atomic_write_text,
    save_features_npz,
    save_table_csv,
)
from tsg.audit.classification import _evaluate_view, _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.ensemble import load_generator_suite_config, realization_seed
from tsg.audit.features import (
    SPECTRAL_DESCRIPTOR_IDS,
    TOPOLOGICAL_DESCRIPTOR_IDS,
    descriptor_kind_mask,
)
from tsg.audit.health import diagnose_and_clean
from tsg.audit.phase_maps import (
    DEFAULT_PHASE_MAPS_CONFIG,
    PhaseMapsAuditConfig,
    _extract_matrix_for_series,
    _limit_blas_threads,
    _noise_seed,
    _records_to_xy,
    snr_label,
)
from tsg.descriptors.config import DescriptorConfig
from tsg.descriptors.pipeline import DescriptorPipeline
from tsg.generators.config import GeneratorSuiteConfig
from tsg.generators.perturbations import add_white_noise_snr
from tsg.generators.registry import build_generator
from tsg.graphs.config import TS2GSuiteConfig
from tsg.graphs.registry import build_transformers
from tsg.graphs.similarity import contiguous_windows, pairwise_pearson

logger = logging.getLogger(__name__)

# Paper Table of descriptors, excluding the two directional constants.
PAPER_TOPOLOGICAL_IDS: tuple[str, ...] = (
    "comp",
    "lcc",
    "c_avg",
    "e_glob",
    "assortativity_r",
    "cv_k",
    "h_pk",
    "skew_k",
    "l_lcc",
    "d_lcc",
)
# A priori quartet: connectivity, local closure, degree entropy, routing.
# Stored in paper-table order so the key matches ``itertools.combinations``.
CANONICAL_QUARTET: tuple[str, ...] = ("lcc", "c_avg", "e_glob", "h_pk")
SPECTRAL_4: tuple[str, ...] = SPECTRAL_DESCRIPTOR_IDS
SPECTRAL_3_NO_LAMBDA2_G: tuple[str, ...] = (
    "lambda2_lcc",
    "lambda2_tilde",
    "lambda_max",
)
SPECTRAL_ONLY_LAMBDA2_G: tuple[str, ...] = ("lambda2_g",)
SPECTRAL_VARIANTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("spectral_4", SPECTRAL_4),
    ("spectral_3_no_lambda2_g", SPECTRAL_3_NO_LAMBDA2_G),
    ("spectral_only_lambda2_g", SPECTRAL_ONLY_LAMBDA2_G),
)

GROUP_A: tuple[str, ...] = ("NVG", "HVG", "STN", "OPN")
GROUP_B: tuple[str, ...] = ("RN", "Correlation", "Segment")
GROUP_B_PLUS: tuple[str, ...] = ("RN", "kNN", "Correlation", "Segment")
GROUP_KNN: tuple[str, ...] = ("kNN",)
GROUP_FULL: tuple[str, ...] = (
    "NVG",
    "HVG",
    "RN",
    "kNN",
    "STN",
    "OPN",
    "Correlation",
    "Segment",
)
METHOD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Full", GROUP_FULL),
    ("A", GROUP_A),
    ("B", GROUP_B),
    ("B+", GROUP_B_PLUS),
    ("kNN", GROUP_KNN),
)
CONTROL2_GROUPS: tuple[str, ...] = ("Full", "A", "B")
SUBABLATION_GROUPS: tuple[str, ...] = ("A", "B")
MODELS: tuple[str, ...] = ("random_forest", "logistic")

# Pre-registered decision rule at N=1500, random forest, median Topo-4 gap.
GROWTH_STRONG: float = 0.050
GROWTH_STABLE_MAX: float = 0.030
GAP_AT_ZERO_MIN: float = 0.050
PRIMARY_N: int = 1500
PRIMARY_MODEL: str = "random_forest"
QUARTET_SAMPLE_SIZE: int = 30
QUARTET_BUDGET_S: float = 180.0

RQ5_N_GRID: tuple[int, ...] = (500, 1000, 1500)
RQ5_SNR_GRID: tuple[float | None, ...] = (None, 20.0, 10.0, 0.0)
RQ5_REALIZATIONS: int = 20
RQ5_N_STEPS_NOMINAL: int = 1500


def rho_max_bound(snr_db: float | None) -> float:
    """Population correlation ceiling under independent additive white noise.

    If two windows carry the same signal of variance ``v`` and independent
    noise of variance ``σ²``, the observed Pearson correlation is

    ``ρ = v / (v + σ²) = SNR_lin / (1 + SNR_lin)``,

    where ``SNR_lin = 10^(SNR_dB / 10)`` and ``SNR_dB = 10 log10(v / σ²)``.
    This is the calibration used by :func:`add_white_noise_snr`. A clean
    series (infinite SNR) has ``ρ_max = 1``. The bound is population-level:
    a finite window can overshoot it.
    """
    if snr_db is None:
        return 1.0
    snr_value = float(snr_db)
    if not np.isfinite(snr_value):
        return 1.0
    snr_lin = 10.0 ** (snr_value / 10.0)
    return float(snr_lin / (1.0 + snr_lin))


def paper_topological_quartets() -> tuple[tuple[str, ...], ...]:
    """Return every 4-subset of the ten paper topological descriptors.

    Order follows :func:`itertools.combinations` on
    :data:`PAPER_TOPOLOGICAL_IDS`, so the enumeration is deterministic and
    does not use a supervised importance ranking.
    """
    return tuple(combinations(PAPER_TOPOLOGICAL_IDS, 4))


def sample_quartets(k: int, seed: int) -> tuple[tuple[str, ...], ...]:
    """Draw ``k`` quartets without replacement from a fixed seed.

    Indices are sorted after sampling so the emitted order does not depend
    on the generator's permutation of the chosen subset.
    """
    universe = paper_topological_quartets()
    if k >= len(universe):
        return universe
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(universe), size=int(k), replace=False))
    return tuple(universe[int(i)] for i in picked)


def quartet_key(descriptors: Sequence[str]) -> str:
    """Stable identifier for one descriptor subset."""
    return "|".join(descriptors)


@dataclass(frozen=True)
class GapPair:
    """Topological-minus-spectral Macro-F1 gap at clean SNR and at 0 dB."""

    clean: float
    snr0: float

    @property
    def growth(self) -> float:
        """Change in the gap from a clean series to 0 dB."""
        return float(self.snr0) - float(self.clean)


def _opposite_sign(left: float, right: float) -> bool:
    """True when the two growths are nonzero and point in opposite directions."""
    return (left > 0.0 and right < 0.0) or (left < 0.0 and right > 0.0)


def _pair_is_finite(pair: GapPair) -> bool:
    return bool(np.isfinite(pair.clean) and np.isfinite(pair.snr0))


def _gap_is_strong(pair: GapPair) -> bool:
    """True when noise widens the gap by the pre-registered margin."""
    return bool(pair.growth >= GROWTH_STRONG and pair.snr0 >= GAP_AT_ZERO_MIN)


def classify_scenario(
    group_a_median: GapPair,
    group_b_median: GapPair,
    group_a_quartet: GapPair,
    group_b_quartet: GapPair,
) -> str:
    """Classify the pre-registered N=1500 random-forest endpoint.

    Returns
    -------
    str
        ``scenario_1`` when the matched-cardinality gap widens in the
        thresholded group and stays small on the connected group.
        ``scenario_2`` when that gap widens in both groups.
        ``ambiguous`` when the thresholds are missed or the canonical
        quartet reverses the sign of the median growth.
    """
    pairs = (group_a_median, group_b_median, group_a_quartet, group_b_quartet)
    if not all(_pair_is_finite(pair) for pair in pairs):
        return "ambiguous"
    if _opposite_sign(group_a_median.growth, group_a_quartet.growth):
        return "ambiguous"
    if _opposite_sign(group_b_median.growth, group_b_quartet.growth):
        return "ambiguous"
    if _gap_is_strong(group_a_median) and _gap_is_strong(group_b_median):
        return "scenario_2"
    if _gap_is_strong(group_b_median) and group_a_median.growth < GROWTH_STABLE_MAX:
        return "scenario_1"
    return "ambiguous"


def snr_key_from_stored(value: object) -> str:
    """Normalize an SNR cell key after CSV round-trip (``inf`` becomes NaN-like)."""
    if value is None:
        return "inf"
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"inf", "+inf", "none", "nan", "∞"}:
            return "inf"
        value = float(text)
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        return "inf"
    return snr_label(number)


def select_columns(
    columns: Iterable[str],
    methods: Iterable[str],
    descriptors: Iterable[str],
) -> list[str]:
    """Keep columns whose method and descriptor both sit in the requested sets.

    Column order is the order of ``columns``. Selection does not look at labels.
    """
    method_set = set(methods)
    descriptor_set = set(descriptors)
    selected: list[str] = []
    for column in columns:
        parts = str(column).split("__")
        if len(parts) < 3:
            continue
        if parts[-2] in method_set and parts[-1] in descriptor_set:
            selected.append(str(column))
    return selected


def kind_columns(
    columns: Sequence[str],
    kind: str,
    methods: Iterable[str],
) -> list[str]:
    """Apply the published topological or spectral mask, then a method filter.

    Parameters
    ----------
    kind :
        ``"topological"`` or ``"spectral"``, as understood by
        :func:`tsg.audit.features.descriptor_kind_mask`.
    """
    if kind not in {"topological", "spectral"}:
        raise ValueError(f"Unknown descriptor kind {kind!r}")
    mask = descriptor_kind_mask(columns, kind)  # type: ignore[arg-type]
    method_set = set(methods)
    selected: list[str] = []
    for column, keep in zip(columns, mask):
        if not bool(keep):
            continue
        parts = str(column).split("__")
        if len(parts) >= 3 and parts[-2] in method_set:
            selected.append(str(column))
    return selected


def make_rq5_phase_config(
    config_path: Path | str | None = None,
) -> PhaseMapsAuditConfig:
    """Build the published light RQ5 grid (same overrides as the paper export)."""
    path = Path(config_path) if config_path is not None else DEFAULT_PHASE_MAPS_CONFIG
    config = PhaseMapsAuditConfig.from_yaml(path).with_profile("paper")
    audit = replace(
        config.audit,
        n_realizations=RQ5_REALIZATIONS,
        n_steps=RQ5_N_STEPS_NOMINAL,
    )
    return replace(config, audit=audit, n_grid=RQ5_N_GRID, snr_db_grid=RQ5_SNR_GRID)


@dataclass(frozen=True)
class RQ5CausalControlConfig:
    """Paths and grid for the three RQ5 controls."""

    phase: PhaseMapsAuditConfig
    output_dir: Path
    published_f1_csv: Path
    n_workers: int = 1
    window_length: int = 20
    theta_corr: float = 0.75
    quartet_budget_s: float = QUARTET_BUDGET_S
    sample_size: int = QUARTET_SAMPLE_SIZE

    @classmethod
    def paper_defaults(
        cls,
        output_dir: Path,
        published_f1_csv: Path,
        *,
        n_workers: int = 1,
        config_path: Path | str | None = None,
    ) -> RQ5CausalControlConfig:
        """Configuration aligned with ``scripts/export_n1500_snr20_bundle.py``."""
        return cls(
            phase=make_rq5_phase_config(config_path),
            output_dir=Path(output_dir),
            published_f1_csv=Path(published_f1_csv),
            n_workers=max(1, int(n_workers)),
        )


def _cell_stem(n_steps: int, snr_db: float | None) -> str:
    return f"N{int(n_steps)}_SNR{snr_label(snr_db)}"


def _offdiag_correlations(values: NDArray[np.floating], window_length: int) -> NDArray[np.floating]:
    """Upper-triangle Pearson correlations of contiguous windows.

    The diagonal is excluded. Zero-variance windows stay at 0, matching
    :func:`tsg.graphs.similarity.pairwise_pearson`.
    """
    windows = contiguous_windows(np.asarray(values, dtype=float), int(window_length))
    corr = pairwise_pearson(windows)
    row_idx, col_idx = np.triu_indices(corr.shape[0], k=1)
    return np.asarray(corr[row_idx, col_idx], dtype=float)


def _correlation_summary(
    pair_blocks: Sequence[NDArray[np.floating]],
    *,
    snr_db: float | None,
    theta_corr: float,
    window_length: int,
) -> dict[str, Any]:
    """Pool window-pair correlations and the mean absolute-threshold density."""
    if not pair_blocks:
        raise ValueError("correlation summary requires at least one series")
    densities = [
        float(np.mean(np.abs(pairs) >= theta_corr)) if pairs.size else float("nan")
        for pairs in pair_blocks
    ]
    pooled = np.concatenate([np.asarray(pairs, dtype=float) for pairs in pair_blocks])
    rho_max = rho_max_bound(snr_db)
    empirical_max = float(np.max(pooled))
    return {
        "N": None,
        "SNR": snr_label(snr_db),
        "rho_max": rho_max,
        "empirical_p95": float(np.percentile(pooled, 95)),
        "empirical_max": empirical_max,
        "empirical_min": float(np.min(pooled)),
        "max_minus_rho_max": empirical_max - rho_max,
        "mean_edge_density": float(np.mean(densities)),
        "n_series": int(len(pair_blocks)),
        "n_pairs": int(pooled.size),
        "theta_corr": float(theta_corr),
        "window_L": int(window_length),
    }


def _iter_cell_series(
    config: PhaseMapsAuditConfig,
    *,
    n_steps: int,
    snr_db: float | None,
    generator_config: GeneratorSuiteConfig,
) -> Iterable[tuple[str, int, int, NDArray[np.floating]]]:
    """Yield ``(regime, realization, seed, values)`` with the RQ5 noise seeds."""
    audit = config.audit
    gen_cfg = replace(
        generator_config,
        global_params=replace(
            generator_config.global_params,
            n_steps=int(n_steps),
            seed=audit.seed,
            n_samples=1,
        ),
    )
    for dataset_id in audit.regimes:
        generator = build_generator(dataset_id, gen_cfg)
        for realization in range(audit.n_realizations):
            seed = realization_seed(audit.seed, dataset_id, realization)
            series = generator.generate(int(n_steps), seed=seed)
            values = np.asarray(series.values, dtype=float).ravel()
            if snr_db is not None:
                rng = np.random.default_rng(_noise_seed(seed, int(n_steps), snr_db, realization))
                values = add_white_noise_snr(values, float(snr_db), rng)
            yield dataset_id, realization, seed, values


def _build_cell_job(
    n_steps: int,
    snr_db: float | None,
    *,
    config: PhaseMapsAuditConfig,
    generator_config: GeneratorSuiteConfig,
    descriptor_config: DescriptorConfig,
    output_dir: str,
    window_length: int,
    theta_corr: float,
    overwrite: bool,
) -> dict[str, Any]:
    """Build one cell, cache the raw feature matrix, and summarize correlations."""
    _limit_blas_threads()
    stem = _cell_stem(n_steps, snr_db)
    cell_dir = Path(output_dir) / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cell_dir / f"{stem}.npz"
    corr_path = cell_dir / f"{stem}_correlation.json"
    if npz_path.exists() and corr_path.exists() and not overwrite:
        logger.info("Reusing cached cell %s", stem)
        return {"stem": stem, "npz": str(npz_path), "correlation": str(corr_path), "skipped": True}

    audit = config.audit
    ts2g_cfg = TS2GSuiteConfig(methods=audit.methods)
    transformers = {
        transformer.method: transformer
        for transformer in build_transformers(ts2g_cfg)
        if transformer.method in audit.methods
    }
    pipeline = DescriptorPipeline(config=descriptor_config)
    records: list[dict[str, Any]] = []
    pair_blocks: list[NDArray[np.floating]] = []
    expected = len(audit.regimes) * int(audit.n_realizations)
    for dataset_id, realization, seed, values in _iter_cell_series(
        config,
        n_steps=int(n_steps),
        snr_db=snr_db,
        generator_config=generator_config,
    ):
        matrix = _extract_matrix_for_series(
            values,
            dataset_id=dataset_id,
            audit_config=audit,
            transformers=transformers,
            pipeline=pipeline,
        )
        records.append(
            {
                "dataset_id": dataset_id,
                "realization": realization,
                "seed": seed,
                "n_steps": int(n_steps),
                "snr_db": snr_db,
                "matrix": matrix,
            }
        )
        pair_blocks.append(_offdiag_correlations(values, window_length))
    if len(records) != expected:
        raise RuntimeError(f"{stem}: expected {expected} series, built {len(records)}")

    features, labels = _records_to_xy(records, audit.methods)
    save_features_npz(
        npz_path,
        x=features,
        y=labels,
        realization_ids=[int(rec["realization"]) for rec in records],
        n_steps=[int(n_steps)] * len(records),
        snr_db=[snr_db] * len(records),
    )
    summary = _correlation_summary(
        pair_blocks,
        snr_db=snr_db,
        theta_corr=theta_corr,
        window_length=window_length,
    )
    summary["N"] = int(n_steps)
    atomic_write_json(corr_path, summary)
    logger.info(
        "Cached %s rows=%d cols=%d rho_max=%.3f emp_max=%.3f density=%.4f",
        stem,
        features.shape[0],
        features.shape[1],
        summary["rho_max"],
        summary["empirical_max"],
        summary["mean_edge_density"],
    )
    return {"stem": stem, "npz": str(npz_path), "correlation": str(corr_path), "skipped": False}


def load_cached_cell(path: Path, audit: AuditConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Load one raw cell and apply the published unsupervised sanitization.

    ``diagnose_and_clean`` sees only the feature matrix. Labels are not used
    to drop or keep columns.
    """
    payload = np.load(path, allow_pickle=True)
    frame = pd.DataFrame(np.asarray(payload["X"], dtype=float), columns=list(payload["feature_names"]))
    labels = pd.Series(list(payload["y"]), name="regime")
    health = diagnose_and_clean(frame, audit)
    return health.x_clean, labels


def _empty_model_rows(view: str) -> list[dict[str, Any]]:
    return [
        {
            "view": view,
            "model": model_name,
            "macro_f1_mean": float("nan"),
            "macro_f1_std": float("nan"),
            "accuracy_mean": float("nan"),
            "n_features_clean": 0,
        }
        for model_name in MODELS
    ]


def score_feature_frame(
    features: pd.DataFrame,
    labels: pd.Series,
    audit: AuditConfig,
    view: str,
) -> list[dict[str, Any]]:
    """Score RF and LR on one already-sanitized column subset.

    An empty subset is recorded as an absent Macro-F1. No classifier is fit.
    """
    if features.shape[1] == 0:
        return _empty_model_rows(view)
    models = _make_models(audit.seed, rf_n_jobs=1)
    rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        metrics = _evaluate_view(
            features,
            labels,
            view=view,
            model_name=model_name,
            model=model,
            config=audit,
        )
        rows.append(
            {
                "view": view,
                "model": model_name,
                "macro_f1_mean": float(metrics.macro_f1_mean),
                "macro_f1_std": float(metrics.macro_f1_std),
                "accuracy_mean": float(metrics.accuracy_mean),
                "n_features_clean": int(features.shape[1]),
            }
        )
    return rows


def _score_control1_cell(
    npz_path: str,
    n_steps: int,
    snr_key: str,
    audit: AuditConfig,
) -> list[dict[str, Any]]:
    """Score the published 10-versus-4 ablation on every method group."""
    _limit_blas_threads()
    features, labels = load_cached_cell(Path(npz_path), audit)
    rows: list[dict[str, Any]] = []
    for group_name, methods in METHOD_GROUPS:
        for view, kind in (("topological_only", "topological"), ("spectral_only", "spectral")):
            columns = kind_columns(list(features.columns), kind, methods)
            subset = features.loc[:, columns]
            for row in score_feature_frame(subset, labels, audit, view):
                row["N"] = int(n_steps)
                row["SNR"] = snr_key
                row["group"] = group_name
                rows.append(row)
    logger.info("Control 1 scored N=%s SNR=%s (%d rows)", n_steps, snr_key, len(rows))
    return rows


def _score_subablation_cell(
    npz_path: str,
    n_steps: int,
    snr_key: str,
    audit: AuditConfig,
) -> list[dict[str, Any]]:
    """Score spectral variants on groups A and B."""
    _limit_blas_threads()
    features, labels = load_cached_cell(Path(npz_path), audit)
    rows: list[dict[str, Any]] = []
    group_map = dict(METHOD_GROUPS)
    for group_name in SUBABLATION_GROUPS:
        methods = group_map[group_name]
        for variant, descriptors in SPECTRAL_VARIANTS:
            columns = select_columns(features.columns, methods, descriptors)
            subset = features.loc[:, columns]
            for row in score_feature_frame(subset, labels, audit, variant):
                row["N"] = int(n_steps)
                row["SNR"] = snr_key
                row["group"] = group_name
                row["variant"] = variant
                rows.append(row)
    return rows


def _score_quartet_chunk(
    x_values: NDArray[np.floating],
    column_names: list[str],
    quartets: list[list[str]],
    methods: list[str],
    y_values: list[str],
    regimes: list[str],
    seed: int,
    n_folds: int,
    variance_eps: float,
) -> list[dict[str, Any]]:
    """Score a chunk of topological quartets with the published CV protocol."""
    _limit_blas_threads()
    audit = AuditConfig(
        seed=int(seed),
        n_folds=int(n_folds),
        regimes=tuple(regimes),
        variance_eps=float(variance_eps),
    )
    method_set = set(methods)
    positions: dict[str, list[int]] = {desc: [] for desc in PAPER_TOPOLOGICAL_IDS}
    for idx, name in enumerate(column_names):
        parts = str(name).split("__")
        if len(parts) < 3:
            continue
        if parts[-2] in method_set and parts[-1] in positions:
            positions[parts[-1]].append(idx)
    labels = pd.Series(y_values, name="regime")
    models = _make_models(audit.seed, rf_n_jobs=1)
    rows: list[dict[str, Any]] = []
    for descriptors in quartets:
        indices = [idx for desc in descriptors for idx in positions[desc]]
        indices.sort()
        key = quartet_key(descriptors)
        if not indices:
            for model_name in MODELS:
                rows.append(
                    {
                        "quartet": key,
                        "model": model_name,
                        "macro_f1_mean": float("nan"),
                        "macro_f1_std": float("nan"),
                        "accuracy_mean": float("nan"),
                        "n_features_clean": 0,
                    }
                )
            continue
        subset = pd.DataFrame(
            np.asarray(x_values[:, indices], dtype=float),
            columns=[column_names[idx] for idx in indices],
        )
        for model_name, model in models.items():
            metrics = _evaluate_view(
                subset,
                labels,
                view="topo4",
                model_name=model_name,
                model=model,
                config=audit,
            )
            rows.append(
                {
                    "quartet": key,
                    "model": model_name,
                    "macro_f1_mean": float(metrics.macro_f1_mean),
                    "macro_f1_std": float(metrics.macro_f1_std),
                    "accuracy_mean": float(metrics.accuracy_mean),
                    "n_features_clean": int(subset.shape[1]),
                }
            )
    return rows


def _chunk_lists(items: Sequence[Any], n_chunks: int) -> list[list[Any]]:
    count = max(1, min(int(n_chunks), len(items)))
    size = int(math.ceil(len(items) / count))
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


def score_quartets_for_group(
    features: pd.DataFrame,
    labels: pd.Series,
    audit: AuditConfig,
    methods: Sequence[str],
    quartets: Sequence[Sequence[str]],
    *,
    n_workers: int,
) -> pd.DataFrame:
    """Evaluate every requested quartet on one sanitized cell and method group.

    The returned frame is the sampling distribution only. The canonical
    quartet is scored separately when a random sample omits it, and those
    rows are marked ``in_sample=False`` so they do not enter the median.
    """
    column_names = [str(column) for column in features.columns]
    x_values = np.asarray(features.to_numpy(dtype=float), dtype=float)
    y_values = [str(value) for value in labels.tolist()]
    regimes = [str(value) for value in audit.regimes]
    payload = [list(quartet) for quartet in quartets]
    workers = max(1, int(n_workers))
    if workers == 1 or len(payload) <= 1:
        chunks = [payload]
        scored: list[dict[str, Any]] = []
        for chunk in chunks:
            scored.extend(
                _score_quartet_chunk(
                    x_values,
                    column_names,
                    chunk,
                    list(methods),
                    y_values,
                    regimes,
                    int(audit.seed),
                    int(audit.n_folds),
                    float(audit.variance_eps),
                )
            )
    else:
        from joblib import Parallel, delayed

        chunks = _chunk_lists(payload, workers)
        parts: list[list[dict[str, Any]]] = Parallel(n_jobs=workers, backend="loky")(
            delayed(_score_quartet_chunk)(
                x_values,
                column_names,
                chunk,
                list(methods),
                y_values,
                regimes,
                int(audit.seed),
                int(audit.n_folds),
                float(audit.variance_eps),
            )
            for chunk in chunks
        )
        scored = [row for part in parts for row in part]
    return pd.DataFrame(scored)


def load_published_phase_f1(path: Path | str) -> pd.DataFrame:
    """Load the published phase-map Macro-F1 table with normalized SNR keys."""
    frame = pd.read_csv(path)
    required = {"N", "SNR", "view", "model", "macro_f1_mean"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    out = frame.copy()
    out["N"] = out["N"].astype(int)
    out["SNR"] = out["SNR"].map(snr_key_from_stored)
    return out


def round_half_up(value: float, ndigits: int = 3) -> str:
    """Round half away from zero and return a fixed-decimal string."""
    from decimal import Decimal, ROUND_HALF_UP

    quantum = Decimal("1").scaleb(-int(ndigits))
    decimal_value = Decimal(format(float(value), "f"))
    return format(decimal_value.quantize(quantum, rounding=ROUND_HALF_UP), "f")


def reproduction_lock_table(
    recomputed: pd.DataFrame,
    published: pd.DataFrame,
    *,
    ndigits: int = 3,
) -> pd.DataFrame:
    """Compare Full-group Topo-10 and Spectral-4 scores with the published CSV.

    A cell matches when both Macro-F1 values agree after half-up rounding to
    ``ndigits`` decimals. This is the gate that must pass before any
    mechanistic reading of the new controls.
    """
    focus = recomputed.loc[
        (recomputed["group"] == "Full")
        & (recomputed["view"].isin(["topological_only", "spectral_only"]))
    ].copy()
    rows: list[dict[str, Any]] = []
    for record in focus.itertuples(index=False):
        snr_key = snr_key_from_stored(record.SNR)
        match = published.loc[
            (published["N"] == int(record.N))
            & (published["SNR"] == snr_key)
            & (published["view"] == record.view)
            & (published["model"] == record.model)
        ]
        if len(match) != 1:
            raise RuntimeError(
                f"Published table has {len(match)} rows for "
                f"N={record.N} SNR={snr_key} {record.view}/{record.model}"
            )
        published_value = float(match["macro_f1_mean"].iloc[0])
        recomputed_value = float(record.macro_f1_mean)
        published_rounded = round_half_up(published_value, ndigits)
        recomputed_rounded = round_half_up(recomputed_value, ndigits)
        rows.append(
            {
                "N": int(record.N),
                "SNR": snr_key,
                "view": record.view,
                "model": record.model,
                "published_macro_f1": published_value,
                "recomputed_macro_f1": recomputed_value,
                "published_rounded": published_rounded,
                "recomputed_rounded": recomputed_rounded,
                "match": published_rounded == recomputed_rounded,
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("Reproduction lock received no Full-group rows")
    return table.sort_values(["N", "SNR", "view", "model"]).reset_index(drop=True)


def _distribution_rows(block: pd.DataFrame) -> pd.DataFrame:
    """Drop canonical-only rows that were appended outside the random sample."""
    if "in_sample" not in block.columns:
        return block
    flag = block["in_sample"]
    if flag.dtype == object:
        keep = flag.map(lambda value: str(value).strip().lower() not in {"false", "0", "nan"})
    else:
        keep = flag.fillna(True).astype(bool)
    return block.loc[keep]


def _iqr(values: NDArray[np.floating]) -> tuple[float, float, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        empty = float("nan")
        return empty, empty, empty, empty
    q25, q50, q75 = np.percentile(finite, [25, 50, 75])
    return float(q50), float(q25), float(q75), float(q75 - q25)


def summarize_quartet_scores(
    scores: pd.DataFrame,
    control1: pd.DataFrame,
    *,
    quartet_mode: str,
) -> pd.DataFrame:
    """Median and IQR of Topo-4, the canonical quartet, and the gap to Spectral-4."""
    canonical = quartet_key(CANONICAL_QUARTET)
    spectral = control1.loc[control1["view"] == "spectral_only"].copy()
    rows: list[dict[str, Any]] = []
    group_cols = ["N", "SNR", "group", "model"]
    for keys, block in scores.groupby(group_cols, sort=False):
        n_steps, snr_key, group, model = keys
        sample = _distribution_rows(block)
        median, q25, q75, iqr = _iqr(sample["macro_f1_mean"].to_numpy(dtype=float))
        n_scored = int(np.isfinite(sample["macro_f1_mean"].to_numpy(dtype=float)).sum())
        spec = spectral.loc[
            (spectral["N"] == int(n_steps))
            & (spectral["SNR"].map(snr_key_from_stored) == snr_key_from_stored(snr_key))
            & (spectral["group"] == group)
            & (spectral["model"] == model)
        ]
        if len(spec) != 1:
            raise RuntimeError(
                f"Expected one Spectral-4 row for N={n_steps} SNR={snr_key} {group}/{model}"
            )
        spectral_f1 = float(spec["macro_f1_mean"].iloc[0])
        spectral_n = int(spec["n_features_clean"].iloc[0])
        canon = block.loc[block["quartet"] == canonical]
        if canon.empty:
            canonical_f1 = float("nan")
            canonical_n = 0
        else:
            inside = _distribution_rows(canon)
            chosen = inside if not inside.empty else canon
            canonical_f1 = float(chosen["macro_f1_mean"].iloc[0])
            canonical_n = int(chosen["n_features_clean"].iloc[0])
        rows.append(
            {
                "N": int(n_steps),
                "SNR": snr_key_from_stored(snr_key),
                "group": group,
                "model": model,
                "quartet_mode": quartet_mode,
                "n_quartets": int(sample["quartet"].nunique()),
                "n_scored": n_scored,
                "topo4_median": median,
                "topo4_q25": q25,
                "topo4_q75": q75,
                "topo4_iqr": iqr,
                "spectral4_macro_f1": spectral_f1,
                "spectral4_n_features": spectral_n,
                "gap_median": median - spectral_f1,
                "canonical_quartet": canonical,
                "canonical_macro_f1": canonical_f1,
                "canonical_n_features": canonical_n,
                "gap_canonical": canonical_f1 - spectral_f1,
            }
        )
    return pd.DataFrame(rows).sort_values(["N", "SNR", "group", "model"]).reset_index(drop=True)


def _gap_from_summary(summary: pd.DataFrame, group: str, model: str, column: str) -> GapPair:
    """Read the clean and 0 dB gaps for the primary length."""
    block = summary.loc[
        (summary["N"] == PRIMARY_N) & (summary["group"] == group) & (summary["model"] == model)
    ]

    def _value(snr_key: str) -> float:
        hit = block.loc[block["SNR"].map(snr_key_from_stored) == snr_key, column]
        if len(hit) != 1:
            return float("nan")
        return float(hit.iloc[0])

    return GapPair(clean=_value("inf"), snr0=_value("0"))


def build_decision(summary: pd.DataFrame) -> dict[str, Any]:
    """Apply the pre-registered rule to the Control-2 summary."""
    median_a = _gap_from_summary(summary, "A", PRIMARY_MODEL, "gap_median")
    median_b = _gap_from_summary(summary, "B", PRIMARY_MODEL, "gap_median")
    quartet_a = _gap_from_summary(summary, "A", PRIMARY_MODEL, "gap_canonical")
    quartet_b = _gap_from_summary(summary, "B", PRIMARY_MODEL, "gap_canonical")
    scenario = classify_scenario(median_a, median_b, quartet_a, quartet_b)
    sign_conflict = _opposite_sign(median_a.growth, quartet_a.growth) or _opposite_sign(
        median_b.growth, quartet_b.growth
    )

    def _dump(pair: GapPair) -> dict[str, float]:
        return {"clean": pair.clean, "snr0": pair.snr0, "growth": pair.growth}

    return {
        "scenario": scenario,
        "primary_N": PRIMARY_N,
        "primary_model": PRIMARY_MODEL,
        "thresholds": {
            "growth_strong": GROWTH_STRONG,
            "growth_stable_max": GROWTH_STABLE_MAX,
            "gap_at_0db_min": GAP_AT_ZERO_MIN,
        },
        "group_A_median": _dump(median_a),
        "group_B_median": _dump(median_b),
        "group_A_canonical": _dump(quartet_a),
        "group_B_canonical": _dump(quartet_b),
        "quartet_sign_conflict": bool(sign_conflict),
        "canonical_quartet": list(CANONICAL_QUARTET),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def read_result_table(path: Path) -> pd.DataFrame:
    """Read one control CSV and restore SNR keys."""
    frame = pd.read_csv(path)
    if "N" in frame.columns:
        frame["N"] = frame["N"].astype(int)
    if "SNR" in frame.columns:
        frame["SNR"] = frame["SNR"].map(snr_key_from_stored)
    return frame


def _partial_dir(output_dir: Path) -> Path:
    path = output_dir / "partial"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _mode_path(output_dir: Path) -> Path:
    return output_dir / "quartet_mode.json"


class RQ5CausalControlPipeline:
    """Build the RQ5 cache and score the three pre-registered controls."""

    def __init__(
        self,
        config: RQ5CausalControlConfig,
        *,
        generator_config: GeneratorSuiteConfig | None = None,
        descriptor_config: DescriptorConfig | None = None,
    ) -> None:
        methods = set(config.phase.audit.methods)
        if methods != set(GROUP_FULL):
            raise ValueError(
                f"RQ5 methods {sorted(methods)} do not match the eight-method panel"
            )
        self.config = config
        self.generator_config = generator_config or load_generator_suite_config()
        self.descriptor_config = descriptor_config or DescriptorConfig()

    def cell_npz(self, n_steps: int, snr_db: float | None) -> Path:
        """Path of the cached raw feature matrix for one cell."""
        return self.config.output_dir / "cells" / f"{_cell_stem(n_steps, snr_db)}.npz"

    def cell_correlation_json(self, n_steps: int, snr_db: float | None) -> Path:
        """Path of the Correlation-window summary for one cell."""
        stem = _cell_stem(n_steps, snr_db)
        return self.config.output_dir / "cells" / f"{stem}_correlation.json"

    def _grid(self) -> list[tuple[int, float | None]]:
        return [
            (int(n_steps), snr_db)
            for n_steps in self.config.phase.n_grid
            for snr_db in self.config.phase.snr_db_grid
        ]

    def build_cache(self, *, overwrite: bool = False) -> None:
        """Construct every grid cell that is not already on disk."""
        _limit_blas_threads()
        jobs = self._grid()
        workers = self.config.n_workers
        logger.info(
            "Building %d RQ5 cells with %d workers (R=%d, seed=%d)",
            len(jobs),
            workers,
            self.config.phase.audit.n_realizations,
            self.config.phase.audit.seed,
        )
        if workers == 1:
            for n_steps, snr_db in jobs:
                _build_cell_job(
                    n_steps,
                    snr_db,
                    config=self.config.phase,
                    generator_config=self.generator_config,
                    descriptor_config=self.descriptor_config,
                    output_dir=str(self.config.output_dir),
                    window_length=self.config.window_length,
                    theta_corr=self.config.theta_corr,
                    overwrite=overwrite,
                )
            return
        from joblib import Parallel, delayed

        Parallel(n_jobs=workers, backend="loky")(
            delayed(_build_cell_job)(
                n_steps,
                snr_db,
                config=self.config.phase,
                generator_config=self.generator_config,
                descriptor_config=self.descriptor_config,
                output_dir=str(self.config.output_dir),
                window_length=self.config.window_length,
                theta_corr=self.config.theta_corr,
                overwrite=overwrite,
            )
            for n_steps, snr_db in jobs
        )

    def score_control1(self) -> pd.DataFrame:
        """Stratified Topo-10 versus Spectral-4 ablation, including the Full lock."""
        audit = self.config.phase.audit
        jobs = [
            (str(self.cell_npz(n_steps, snr_db)), int(n_steps), snr_label(snr_db))
            for n_steps, snr_db in self._grid()
        ]
        rows: list[dict[str, Any]] = []
        workers = self.config.n_workers
        if workers == 1:
            for npz_path, n_steps, snr_key in jobs:
                rows.extend(_score_control1_cell(npz_path, n_steps, snr_key, audit))
        else:
            from joblib import Parallel, delayed

            parts: list[list[dict[str, Any]]] = Parallel(n_jobs=workers, backend="loky")(
                delayed(_score_control1_cell)(npz_path, n_steps, snr_key, audit)
                for npz_path, n_steps, snr_key in jobs
            )
            rows = [row for part in parts for row in part]
        frame = pd.DataFrame(rows)
        frame["SNR"] = frame["SNR"].map(snr_key_from_stored)
        return frame.sort_values(["N", "SNR", "group", "view", "model"]).reset_index(drop=True)

    def score_subablation(self) -> pd.DataFrame:
        """Spectral-4, Spectral-3 and lambda2(G)-only at N=1500."""
        audit = self.config.phase.audit
        jobs = [
            (str(self.cell_npz(PRIMARY_N, snr_db)), PRIMARY_N, snr_label(snr_db))
            for snr_db in self.config.phase.snr_db_grid
        ]
        rows: list[dict[str, Any]] = []
        for npz_path, n_steps, snr_key in jobs:
            rows.extend(_score_subablation_cell(npz_path, n_steps, snr_key, audit))
            logger.info("Spectral sub-ablation scored SNR=%s", snr_key)
        frame = pd.DataFrame(rows)
        frame["SNR"] = frame["SNR"].map(snr_key_from_stored)
        return frame.sort_values(["N", "SNR", "group", "variant", "model"]).reset_index(drop=True)

    def _quartets_for_mode(self, mode: str) -> tuple[tuple[str, ...], ...]:
        if mode == "exhaustive":
            return paper_topological_quartets()
        if mode == "sample_k30":
            return sample_quartets(self.config.sample_size, self.config.phase.audit.seed)
        raise ValueError(f"Unknown quartet mode {mode!r}")

    def _score_one_block(
        self,
        n_steps: int,
        snr_db: float | None,
        group: str,
        quartets: Sequence[Sequence[str]],
    ) -> tuple[pd.DataFrame, float]:
        """Score one cell and method group. Returns scores and elapsed seconds."""
        audit = self.config.phase.audit
        features, labels = load_cached_cell(self.cell_npz(n_steps, snr_db), audit)
        methods = dict(METHOD_GROUPS)[group]
        logger.info(
            "Control 2 scoring N=%s SNR=%s group=%s quartets=%d",
            n_steps,
            snr_label(snr_db),
            group,
            len(quartets),
        )
        started = time.perf_counter()
        scored = score_quartets_for_group(
            features,
            labels,
            audit,
            methods,
            quartets,
            n_workers=self.config.n_workers,
        )
        elapsed = time.perf_counter() - started
        scored.insert(0, "group", group)
        scored.insert(0, "SNR", snr_label(snr_db))
        scored.insert(0, "N", int(n_steps))
        scored["in_sample"] = True
        logger.info(
            "Control 2 finished N=%s SNR=%s group=%s in %.1fs",
            n_steps,
            snr_label(snr_db),
            group,
            elapsed,
        )
        return scored, elapsed

    def _block_path(self, n_steps: int, snr_db: float | None, group: str) -> Path:
        safe_group = group.replace("+", "plus")
        return _partial_dir(self.config.output_dir) / (
            f"control2_{_cell_stem(n_steps, snr_db)}_{safe_group}.csv"
        )

    def score_control2(self) -> tuple[pd.DataFrame, str]:
        """Enumerate Topo-4 subsets, falling back to K=30 if one block is too slow.

        Returns the long score table and the mode name (``exhaustive`` or
        ``sample_k30``). Existing partial CSVs are reused.
        """
        blocks = [
            (n_steps, snr_db, group)
            for n_steps, snr_db in self._grid()
            for group in CONTROL2_GROUPS
        ]
        mode_file = _mode_path(self.config.output_dir)
        mode: str | None = None
        if mode_file.exists():
            mode = str(json.loads(mode_file.read_text(encoding="utf-8"))["mode"])
            logger.info("Reusing quartet mode %s", mode)

        frames: list[pd.DataFrame] = []
        probe_done = False
        for n_steps, snr_db, group in blocks:
            path = self._block_path(n_steps, snr_db, group)
            if path.exists():
                stored = read_result_table(path)
                if "in_sample" not in stored.columns:
                    stored["in_sample"] = True
                frames.append(stored)
                if mode is None:
                    n_unique = int(frames[-1]["quartet"].nunique())
                    mode = "exhaustive" if n_unique >= len(paper_topological_quartets()) else "sample_k30"
                    atomic_write_json(
                        mode_file,
                        {"mode": mode, "inferred_from": path.name, "n_quartets": n_unique},
                    )
                    logger.info("Inferred quartet mode %s from %s", mode, path.name)
                continue
            if mode is None:
                probe, elapsed = self._score_one_block(
                    n_steps,
                    snr_db,
                    group,
                    paper_topological_quartets(),
                )
                if elapsed > self.config.quartet_budget_s:
                    mode = "sample_k30"
                    logger.warning(
                        "Quartet block took %.1fs (budget %.1fs); switching to K=%d",
                        elapsed,
                        self.config.quartet_budget_s,
                        self.config.sample_size,
                    )
                    probe, _elapsed = self._score_one_block(
                        n_steps,
                        snr_db,
                        group,
                        self._quartets_for_mode(mode),
                    )
                else:
                    mode = "exhaustive"
                atomic_write_json(
                    mode_file,
                    {
                        "mode": mode,
                        "probe_seconds": elapsed,
                        "budget_seconds": self.config.quartet_budget_s,
                        "n_quartets": int(probe["quartet"].nunique()),
                    },
                )
                save_table_csv(path, probe)
                frames.append(probe)
                probe_done = True
                continue
            if probe_done and path.exists():
                continue
            scored, _elapsed = self._score_one_block(
                n_steps,
                snr_db,
                group,
                self._quartets_for_mode(mode),
            )
            save_table_csv(path, scored)
            frames.append(scored)
        if not frames:
            raise RuntimeError("Control 2 produced no quartet scores")
        long_scores = pd.concat(frames, ignore_index=True)
        long_scores["SNR"] = long_scores["SNR"].map(snr_key_from_stored)
        if mode is None:
            raise RuntimeError("Quartet mode was not decided")
        return long_scores, mode

    def control3_table(self) -> pd.DataFrame:
        """Stack the per-cell correlation summaries written during the cache build."""
        rows: list[dict[str, Any]] = []
        for n_steps, snr_db in self._grid():
            path = self.cell_correlation_json(n_steps, snr_db)
            if not path.exists():
                raise FileNotFoundError(f"Missing correlation summary {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["N"] = int(n_steps)
            payload["SNR"] = snr_label(snr_db)
            rows.append(payload)
        frame = pd.DataFrame(rows)
        columns = [
            "N",
            "SNR",
            "rho_max",
            "empirical_p95",
            "empirical_max",
            "empirical_min",
            "max_minus_rho_max",
            "mean_edge_density",
            "n_series",
            "n_pairs",
            "theta_corr",
            "window_L",
        ]
        return frame[columns].sort_values(["N", "SNR"]).reset_index(drop=True)

    def write_tables(
        self,
        *,
        control1: pd.DataFrame,
        lock: pd.DataFrame,
        subablation: pd.DataFrame | None,
        quartet_scores: pd.DataFrame | None,
        summary: pd.DataFrame | None,
        control3: pd.DataFrame,
        decision: Mapping[str, Any] | None,
    ) -> None:
        """Persist CSV and JSON artifacts under the configured output directory."""
        tables = self.config.output_dir / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        save_table_csv(tables / "control1_stratified.csv", control1)
        save_table_csv(tables / "lock_reproduction.csv", lock)
        save_table_csv(tables / "control3_correlation_bound.csv", control3)
        if subablation is not None:
            save_table_csv(tables / "control1_spectral_subablation.csv", subablation)
        if quartet_scores is not None:
            save_table_csv(tables / "control2_quartet_scores.csv", quartet_scores)
        if summary is not None:
            save_table_csv(tables / "control2_summary.csv", summary)
        if decision is not None:
            atomic_write_json(tables / "scenario.json", _json_safe(dict(decision)))

    def render_summary_text(
        self,
        *,
        lock: pd.DataFrame,
        control1: pd.DataFrame,
        subablation: pd.DataFrame | None,
        summary: pd.DataFrame | None,
        control3: pd.DataFrame,
        decision: Mapping[str, Any] | None,
    ) -> str:
        """Plain-text tables used in the log and the HTML report."""
        lines = [
            "RQ5 causal controls",
            f"seed={self.config.phase.audit.seed}  R={self.config.phase.audit.n_realizations}"
            f"  folds={self.config.phase.audit.n_folds}",
            f"lock_matches={int(lock['match'].sum())}/{len(lock)}",
            "",
            "Control 1 — Topo-10 vs Spectral-4 (Macro-F1)",
            _format_control1(control1),
            "",
            "Control 3 — correlation attenuation bound",
            control3.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        ]
        if subablation is not None and not subablation.empty:
            lines.extend(["", "Control 1b — spectral sub-ablation at N=1500", _format_subablation(subablation)])
        if summary is not None and not summary.empty:
            lines.extend(["", "Control 2 — matched cardinality", _format_control2(summary)])
        if decision is not None:
            lines.extend(["", "Decision", json.dumps(_json_safe(dict(decision)), indent=2)])
        return "\n".join(lines) + "\n"

    def write_html(
        self,
        summary_text: str,
        *,
        control1: pd.DataFrame,
        summary: pd.DataFrame | None,
        control3: pd.DataFrame,
        decision: Mapping[str, Any] | None,
    ) -> Path:
        """Write a self-contained HTML report with embedded figures."""
        figure_dir = self.config.output_dir / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        images: list[tuple[str, str]] = []
        gap_png = _plot_control1_gaps(control1)
        images.append(("Control 1 gaps", _png_b64(_save_png(figure_dir / "control1_gaps.png", gap_png))))
        if summary is not None and not summary.empty:
            matched = _plot_control2(summary)
            images.append(
                ("Control 2 matched cardinality", _png_b64(_save_png(figure_dir / "control2_matched.png", matched)))
            )
        bound = _plot_control3(control3)
        images.append(
            ("Control 3 correlation bound", _png_b64(_save_png(figure_dir / "control3_bound.png", bound)))
        )
        scenario = "pending" if decision is None else str(decision.get("scenario", "pending"))
        image_html = "\n".join(
            f"<section><h2>{title}</h2><img alt='{title}' src='data:image/png;base64,{payload}'/></section>"
            for title, payload in images
        )
        import html as html_lib

        page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>RQ5 causal controls</title>
  <style>
    body {{ font-family: "IBM Plex Sans", "Segoe UI", sans-serif; margin: 1.5rem auto; max-width: 1100px; color: #1c1a16; }}
    h1 {{ font-size: 1.6rem; }}
    pre {{ background: #f7f5f1; padding: 1rem; overflow-x: auto; font-size: 0.78rem; line-height: 1.35; }}
    img {{ width: 100%; }}
    .scenario {{ display: inline-block; padding: 0.3rem 0.7rem; background: #0f5c4c; color: white; font-weight: 700; }}
  </style>
</head>
<body>
  <h1>RQ5 causal controls</h1>
  <p>Scenario: <span class="scenario">{html_lib.escape(scenario)}</span></p>
  <p>Sanitization is the published unsupervised column screen. Quartets are enumerated
  from the ten topological descriptors without using labels.</p>
  <section><h2>Numerical summary</h2><pre>{html_lib.escape(summary_text)}</pre></section>
  {image_html}
</body>
</html>
"""
        path = self.config.output_dir / "index.html"
        atomic_write_text(path, page)
        logger.info("Wrote HTML report %s", path)
        return path

    def run(self, *, overwrite_cache: bool = False) -> dict[str, Any]:
        """Build, lock, score, and write every artifact.

        If the Full-group reproduction lock fails, Control 2 is not scored and
        the returned scenario is ``lock_failed``.
        """
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.build_cache(overwrite=overwrite_cache)
        control1 = self.score_control1()
        published = load_published_phase_f1(self.config.published_f1_csv)
        lock = reproduction_lock_table(control1, published)
        passed = bool(lock["match"].all())
        control3 = self.control3_table()
        if not passed:
            self.write_tables(
                control1=control1,
                lock=lock,
                subablation=None,
                quartet_scores=None,
                summary=None,
                control3=control3,
                decision={"scenario": "lock_failed", "n_mismatches": int((~lock["match"]).sum())},
            )
            text = self.render_summary_text(
                lock=lock,
                control1=control1,
                subablation=None,
                summary=None,
                control3=control3,
                decision={"scenario": "lock_failed"},
            )
            atomic_write_text(self.config.output_dir / "summary.txt", text)
            self.write_html(text, control1=control1, summary=None, control3=control3, decision={"scenario": "lock_failed"})
            logger.error("Reproduction lock failed on %d cells", int((~lock["match"]).sum()))
            return {"scenario": "lock_failed", "lock_passed": False, "summary": text}

        subablation = self.score_subablation()
        quartet_scores, mode = self.score_control2()
        extra = self._score_canonical(quartet_scores)
        if not extra.empty:
            quartet_scores = pd.concat([quartet_scores, extra], ignore_index=True)
        summary = summarize_quartet_scores(quartet_scores, control1, quartet_mode=mode)
        decision = build_decision(summary)
        self.write_tables(
            control1=control1,
            lock=lock,
            subablation=subablation,
            quartet_scores=quartet_scores,
            summary=summary,
            control3=control3,
            decision=decision,
        )
        text = self.render_summary_text(
            lock=lock,
            control1=control1,
            subablation=subablation,
            summary=summary,
            control3=control3,
            decision=decision,
        )
        atomic_write_text(self.config.output_dir / "summary.txt", text)
        self.write_html(
            text,
            control1=control1,
            summary=summary,
            control3=control3,
            decision=decision,
        )
        logger.info("Scenario decision: %s", decision["scenario"])
        return {"scenario": decision["scenario"], "lock_passed": True, "summary": text, "decision": decision}

    def _score_canonical(self, existing: pd.DataFrame) -> pd.DataFrame:
        """Score the canonical quartet on blocks where the sample omitted it."""
        frames: list[pd.DataFrame] = []
        canonical = quartet_key(CANONICAL_QUARTET)
        present = existing.loc[existing["quartet"] == canonical, ["N", "SNR", "group"]]
        present_keys = {
            (int(row.N), snr_key_from_stored(row.SNR), str(row.group)) for row in present.itertuples(index=False)
        }
        for n_steps, snr_db, group in (
            (n_steps, snr_db, group)
            for n_steps, snr_db in self._grid()
            for group in CONTROL2_GROUPS
        ):
            key = (int(n_steps), snr_label(snr_db), group)
            if key in present_keys:
                continue
            scored, _elapsed = self._score_one_block(n_steps, snr_db, group, (CANONICAL_QUARTET,))
            scored["in_sample"] = False
            frames.append(scored)
        if not frames:
            return pd.DataFrame()
        extra = pd.concat(frames, ignore_index=True)
        extra["SNR"] = extra["SNR"].map(snr_key_from_stored)
        return extra


def _format_control1(frame: pd.DataFrame) -> str:
    pivot_rows: list[dict[str, Any]] = []
    for (n_steps, snr_key, group, model), block in frame.groupby(["N", "SNR", "group", "model"], sort=False):
        topo = block.loc[block["view"] == "topological_only", "macro_f1_mean"]
        spec = block.loc[block["view"] == "spectral_only", "macro_f1_mean"]
        topo_v = float(topo.iloc[0]) if len(topo) else float("nan")
        spec_v = float(spec.iloc[0]) if len(spec) else float("nan")
        pivot_rows.append(
            {
                "N": int(n_steps),
                "SNR": snr_key,
                "group": group,
                "model": model,
                "topo10": topo_v,
                "spectral4": spec_v,
                "gap": topo_v - spec_v,
            }
        )
    table = pd.DataFrame(pivot_rows)
    return table.to_string(index=False, float_format=lambda value: f"{value:.6f}")


def _format_subablation(frame: pd.DataFrame) -> str:
    keep = frame.loc[:, ["N", "SNR", "group", "variant", "model", "macro_f1_mean", "n_features_clean"]]
    return keep.to_string(index=False, float_format=lambda value: f"{value:.6f}")


def _format_control2(frame: pd.DataFrame) -> str:
    keep = frame.loc[
        :,
        [
            "N",
            "SNR",
            "group",
            "model",
            "n_quartets",
            "topo4_median",
            "topo4_iqr",
            "spectral4_macro_f1",
            "gap_median",
            "canonical_macro_f1",
            "gap_canonical",
        ],
    ]
    return keep.to_string(index=False, float_format=lambda value: f"{value:.6f}")


def _save_png(path: Path, figure: Any) -> bytes:
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    figure.savefig(path, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def _png_b64(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def _snr_positions(keys: Sequence[str]) -> list[str]:
    order = ["inf", "20", "10", "0"]
    return [key for key in order if key in set(keys)]


def _plot_control1_gaps(frame: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt
    """RF Macro-F1 of Topo-10 and Spectral-4 by connectivity group."""
    snr_keys = _snr_positions(frame["SNR"].map(snr_key_from_stored).unique())
    groups = ["Full", "A", "B", "B+", "kNN"]
    lengths = sorted(int(value) for value in frame["N"].unique())
    fig, axes = plt.subplots(len(groups), 1, figsize=(8.2, 11.5), sharex=True)
    if len(groups) == 1:
        axes = [axes]
    x = np.arange(len(snr_keys), dtype=float)
    for ax, group in zip(axes, groups):
        for n_steps, color in zip(lengths, ("#1f6a62", "#c47b2b", "#a34536")):
            for view, marker in (("topological_only", "o"), ("spectral_only", "s")):
                ys = []
                for snr_key in snr_keys:
                    hit = frame.loc[
                        (frame["N"] == n_steps)
                        & (frame["SNR"].map(snr_key_from_stored) == snr_key)
                        & (frame["group"] == group)
                        & (frame["view"] == view)
                        & (frame["model"] == "random_forest"),
                        "macro_f1_mean",
                    ]
                    ys.append(float(hit.iloc[0]) if len(hit) else float("nan"))
                ax.plot(
                    x,
                    ys,
                    marker=marker,
                    color=color,
                    linestyle="-" if view == "topological_only" else "--",
                    label=f"N={n_steps} {view.split('_')[0]}",
                )
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"Group {group}")
        ax.set_ylim(0.2, 1.05)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    axes[0].legend(ncol=3, fontsize=7, loc="lower left")
    axes[-1].set_xticks(list(x))
    axes[-1].set_xticklabels(snr_keys)
    axes[-1].set_xlabel("SNR (dB)")
    fig.suptitle("Control 1 — RF Topo-10 (solid) vs Spectral-4 (dashed)", fontsize=12)
    fig.tight_layout()
    return fig


def _plot_control2(summary: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt
    """Matched-cardinality Topo-4 median and IQR against Spectral-4 at N=1500."""
    snr_keys = _snr_positions(summary["SNR"].map(snr_key_from_stored).unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True, sharey=True)
    x = np.arange(len(snr_keys), dtype=float)
    for row, model in enumerate(MODELS):
        for col, group in enumerate(CONTROL2_GROUPS):
            ax = axes[row, col]
            block = summary.loc[
                (summary["N"] == PRIMARY_N)
                & (summary["group"] == group)
                & (summary["model"] == model)
            ]
            median, low, high, spectral, canonical = [], [], [], [], []
            for snr_key in snr_keys:
                hit = block.loc[block["SNR"].map(snr_key_from_stored) == snr_key]
                if hit.empty:
                    median.append(float("nan"))
                    low.append(float("nan"))
                    high.append(float("nan"))
                    spectral.append(float("nan"))
                    canonical.append(float("nan"))
                    continue
                median.append(float(hit["topo4_median"].iloc[0]))
                low.append(float(hit["topo4_q25"].iloc[0]))
                high.append(float(hit["topo4_q75"].iloc[0]))
                spectral.append(float(hit["spectral4_macro_f1"].iloc[0]))
                canonical.append(float(hit["canonical_macro_f1"].iloc[0]))
            ax.fill_between(x, low, high, color="#1f6a62", alpha=0.18, linewidth=0)
            ax.plot(x, median, color="#1f6a62", marker="o", label="Topo-4 median")
            ax.plot(x, canonical, color="#1f6a62", marker="D", linestyle=":", label="Canonical quartet")
            ax.plot(x, spectral, color="#a34536", marker="s", linestyle="--", label="Spectral-4")
            ax.set_title(f"{group} / {model}")
            ax.set_ylim(0.2, 1.05)
            ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
            if row == 1:
                ax.set_xticks(list(x))
                ax.set_xticklabels(snr_keys)
                ax.set_xlabel("SNR (dB)")
            if col == 0:
                ax.set_ylabel("Macro-F1")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Control 2 — matched cardinality at N=1500", fontsize=12)
    fig.tight_layout()
    return fig


def _plot_control3(frame: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt
    """Theoretical correlation ceiling against the observed window-pair tail."""
    snr_keys = _snr_positions(frame["SNR"].map(snr_key_from_stored).unique())
    lengths = sorted(int(value) for value in frame["N"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    x = np.arange(len(snr_keys), dtype=float)
    for n_steps, color in zip(lengths, ("#1f6a62", "#c47b2b", "#a34536")):
        rho, p95, emp_max, density = [], [], [], []
        for snr_key in snr_keys:
            hit = frame.loc[
                (frame["N"] == n_steps) & (frame["SNR"].map(snr_key_from_stored) == snr_key)
            ]
            rho.append(float(hit["rho_max"].iloc[0]))
            p95.append(float(hit["empirical_p95"].iloc[0]))
            emp_max.append(float(hit["empirical_max"].iloc[0]))
            density.append(float(hit["mean_edge_density"].iloc[0]))
        axes[0].plot(x, rho, color=color, linestyle="--", label=f"N={n_steps} ρ_max")
        axes[0].plot(x, emp_max, color=color, marker="o", label=f"N={n_steps} max")
        axes[0].plot(x, p95, color=color, marker=".", linestyle=":", label=f"N={n_steps} p95")
        axes[1].plot(x, density, color=color, marker="o", label=f"N={n_steps}")
    axes[0].axhline(0.75, color="#444444", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("Pearson correlation")
    axes[0].set_title("Bound, maximum and p95")
    axes[1].set_ylabel("Mean edge density")
    axes[1].set_title(r"Edges with $|\rho| \geq 0.75$")
    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(snr_keys)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    return fig
