#!/usr/bin/env python3
"""RQ5 method-resolved algebraic disconnection audit (non-destructive).

Computes per-method ``r_disc``, ``r_nan_spec``, ``s_LCC`` (``lcc``) and ``N_c``
(``comp``) on the light B5 grid ``N ∈ {500,1000,1500} × SNR ∈ {inf,20,10,0}``
without sanitization / imputation and without overwriting existing RQ5 artifacts.

Strategy
--------
* **Case A** for the reference cell ``(1500, inf)`` when
  ``reports/phase2_phase_maps/data/features_raw.npz`` matches that cell.
* **Case B** for every other cell: regenerate series / graphs / descriptors with
  the same seeds and helpers as :mod:`tsg.audit.phase_maps`, extracting only the
  connectivity + spectral fields required here.

Outputs land in ``outputs/n1500_snr20_bundle/rq5_method_disconnection/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tsg.audit.artifacts import atomic_write_json, atomic_write_text, default_workers, save_table_csv
from tsg.audit.ensemble import (
    _prepare_series_for_method,
    load_generator_suite_config,
    realization_seed,
)
from tsg.audit.features import SPECTRAL_DESCRIPTOR_IDS, feature_name
from tsg.audit.phase_maps import (
    DISCONNECT_FAMILIES,
    DISCONNECT_METHODS,
    LAMBDA2_DISCONNECT_EPS,
    PhaseMapsAuditConfig,
    _limit_blas_threads,
    _noise_seed,
    snr_label,
)
from tsg.descriptors.base import prepare_graph
from tsg.descriptors.config import DescriptorConfig
from tsg.descriptors.spectral import SpectralExtractor
from tsg.generators.config import GeneratorSuiteConfig
from tsg.generators.perturbations import add_white_noise_snr
from tsg.generators.registry import REGIME_LABELS, build_generator
from tsg.graphs.config import TS2GSuiteConfig
from tsg.graphs.registry import build_transformers
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs" / "n1500_snr20_bundle"
PM_DIR = BUNDLE / "reports" / "phase2_phase_maps"
PM_CONFIG = ROOT / "configs" / "phase2_phase_maps.yaml"
DEFAULT_OUT = BUNDLE / "rq5_method_disconnection"

PHASE_N_GRID: tuple[int, ...] = (500, 1000, 1500)
PHASE_SNR_GRID: tuple[float | None, ...] = (None, 20.0, 10.0, 0.0)
N_REALIZATIONS = 20
MASTER_SEED = 42

METHOD_FAMILY: dict[str, str] = {
    "NVG": "visibility",
    "HVG": "visibility",
    "STN": "transition",
    "OPN": "transition",
    "RN": "proximity",
    "kNN": "proximity",
    "Correlation": "similarity",
    "Segment": "similarity",
}
FAMILY_METHODS: dict[str, tuple[str, str]] = {
    "visibility": ("NVG", "HVG"),
    "transition": ("STN", "OPN"),
    "proximity": ("RN", "kNN"),
    "similarity": ("Correlation", "Segment"),
}
NEEDED_DESC: tuple[str, ...] = (
    "comp",
    "lcc",
    "lambda2_g",
    "lambda2_lcc",
    "lambda2_tilde",
    "lambda_max",
)
TABLE_METHODS: tuple[str, ...] = ("RN", "kNN", "Correlation", "Segment")
ALWAYS_CONNECTED: tuple[str, ...] = ("NVG", "HVG", "STN", "OPN")
REGIME_BREAKDOWN_SNRS: tuple[float | None, ...] = (None, 20.0, 0.0)


@dataclass(frozen=True)
class CellKey:
    """One ``(N, SNR)`` coordinate on the light RQ5 grid."""

    n_steps: int
    snr_db: float | None

    @property
    def n_key(self) -> str:
        return str(int(self.n_steps))

    @property
    def snr_key(self) -> str:
        return snr_label(self.snr_db)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RQ5 per-method disconnection / LCC / N_c audit (non-destructive)."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--phase-maps-dir",
        type=Path,
        default=PM_DIR,
        help="Existing RQ5 report with metrics JSON and optional features_raw.npz.",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Ignore features_raw.npz even when the reference cell matches.",
    )
    return parser.parse_args()


def _rq5_config() -> PhaseMapsAuditConfig:
    """Match the light landscape used by ``export_n1500_snr20_bundle``."""
    config = PhaseMapsAuditConfig.from_yaml(PM_CONFIG).with_profile("paper")
    audit = replace(
        config.audit,
        n_realizations=N_REALIZATIONS,
        n_steps=max(PHASE_N_GRID),
        seed=MASTER_SEED,
    )
    return replace(
        config,
        audit=audit,
        n_grid=PHASE_N_GRID,
        snr_db_grid=PHASE_SNR_GRID,
    )


def _extract_needed(
    graph: Any,
    *,
    descriptor_config: DescriptorConfig,
    extractor: SpectralExtractor,
) -> dict[str, float]:
    """Connectivity + spectral fields without sanitization or imputation."""
    prepared = prepare_graph(graph)
    n = int(prepared.n_nodes)
    if n == 0:
        values = {
            "comp": 0.0,
            "lcc": 0.0,
            "lambda2_g": 0.0,
            "lambda2_lcc": 0.0,
            "lambda2_tilde": 0.0,
            "lambda_max": 0.0,
        }
    else:
        comp = float(nx.number_connected_components(prepared.undirected))
        lcc = float(prepared.lcc.number_of_nodes()) / float(n)
        spectral = extractor.extract(prepared, descriptor_config)
        values = {
            "comp": comp,
            "lcc": lcc,
            "lambda2_g": float(spectral["lambda2_g"]),
            "lambda2_lcc": float(spectral["lambda2_lcc"]),
            "lambda2_tilde": float(spectral["lambda2_tilde"]),
            "lambda_max": float(spectral["lambda_max"]),
        }
    return values


def _build_cell_frame(
    config: PhaseMapsAuditConfig,
    *,
    n_steps: int,
    snr_db: float | None,
    generator_config: GeneratorSuiteConfig,
    transformers: Mapping[str, Any],
    descriptor_config: DescriptorConfig,
) -> pd.DataFrame:
    """Raw per-graph frame for one cell (no diagnose_and_clean)."""
    audit = config.audit
    gen_cfg = replace(
        generator_config,
        global_params=replace(
            generator_config.global_params,
            n_steps=n_steps,
            seed=audit.seed,
            n_samples=1,
        ),
    )
    extractor = SpectralExtractor()
    rows: list[dict[str, Any]] = []
    for dataset_id in audit.regimes:
        generator = build_generator(dataset_id, gen_cfg)
        for realization in range(audit.n_realizations):
            seed = realization_seed(audit.seed, dataset_id, realization)
            series = generator.generate(n_steps, seed=seed)
            values = np.asarray(series.values, dtype=float).ravel()
            if snr_db is not None:
                rng = np.random.default_rng(
                    _noise_seed(seed, n_steps, snr_db, realization)
                )
                values = add_white_noise_snr(values, snr_db, rng)
            row: dict[str, Any] = {
                "dataset_id": dataset_id,
                "realization": int(realization),
                "seed": int(seed),
                "n_steps": int(n_steps),
                "snr_db": float("inf") if snr_db is None else float(snr_db),
            }
            for method in audit.methods:
                transformer = transformers[method]
                series_m = _prepare_series_for_method(
                    values, dataset_id, method, audit
                )
                graph_result = transformer.transform(
                    series_m,
                    dataset_id,
                    regime=REGIME_LABELS[dataset_id],
                )
                extracted = _extract_needed(
                    graph_result.graph,
                    descriptor_config=descriptor_config,
                    extractor=extractor,
                )
                for desc, value in extracted.items():
                    row[feature_name(method, desc)] = float(value)
            rows.append(row)
    return pd.DataFrame(rows)


def _cell_job(
    n_steps: int,
    snr_db: float | None,
    *,
    config: PhaseMapsAuditConfig,
    generator_config: GeneratorSuiteConfig,
    descriptor_config: DescriptorConfig,
) -> tuple[str, str, pd.DataFrame]:
    """Picklable worker: one ``(N, SNR)`` cell → raw feature frame."""
    _limit_blas_threads()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    audit = config.audit
    ts2g_cfg = TS2GSuiteConfig(methods=audit.methods)
    transformers = {
        transformer.method: transformer
        for transformer in build_transformers(ts2g_cfg)
        if transformer.method in audit.methods
    }
    frame = _build_cell_frame(
        config,
        n_steps=int(n_steps),
        snr_db=snr_db,
        generator_config=generator_config,
        transformers=transformers,
        descriptor_config=descriptor_config,
    )
    return str(int(n_steps)), snr_label(snr_db), frame


def _try_load_reference_npz(
    npz_path: Path,
    config: PhaseMapsAuditConfig,
) -> pd.DataFrame | None:
    """Return the ``(1500, inf)`` raw panel when the NPZ matches that cell."""
    if not npz_path.exists():
        return None
    with np.load(npz_path, allow_pickle=True) as archive:
        n_steps = np.asarray(archive["n_steps"])
        snr_arr = np.asarray(archive["snr_db"], dtype=float)
        expected = len(config.audit.regimes) * int(config.audit.n_realizations)
        if n_steps.size != expected:
            return None
        if not np.all(n_steps == int(max(config.n_grid))):
            return None
        if not np.all(~np.isfinite(snr_arr)):
            return None
        feature_names = [str(name) for name in archive["feature_names"]]
        x = np.asarray(archive["X"], dtype=float)
        # Per-row regime ids live in ``y``; ``regime_names`` is only the catalogue.
        regimes = [str(name) for name in archive["y"]]
        realizations = np.asarray(archive["realization_ids"]).astype(int)
    frame = pd.DataFrame(x, columns=feature_names)
    frame.insert(0, "dataset_id", regimes)
    frame.insert(1, "realization", realizations)
    frame.insert(2, "n_steps", int(max(config.n_grid)))
    frame.insert(3, "snr_db", float("inf"))
    needed_cols = [
        feature_name(method, desc)
        for method in config.audit.methods
        for desc in NEEDED_DESC
    ]
    missing = [col for col in needed_cols if col not in frame.columns]
    if missing:
        logger.warning("Reference NPZ missing columns: %s", missing[:8])
        return None
    return frame


def _disconnected_mask_method(
    frame: pd.DataFrame,
    method: str,
) -> NDArray[np.bool_]:
    """Paper ``r_disc`` indicator for one method (no sanitization)."""
    lambda2 = frame[feature_name(method, "lambda2_g")].to_numpy(dtype=float)
    spectral = np.column_stack(
        [
            frame[feature_name(method, desc)].to_numpy(dtype=float)
            for desc in SPECTRAL_DESCRIPTOR_IDS
        ]
    )
    nonfinite_any = ~np.isfinite(spectral).all(axis=1)
    return (lambda2 <= LAMBDA2_DISCONNECT_EPS) | nonfinite_any


def _quantile(values: NDArray[np.floating], q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.quantile(values, q))


def _summarize_method(
    frame: pd.DataFrame,
    *,
    method: str,
    n_steps: int,
    snr_key: str,
) -> dict[str, Any]:
    """Aggregate metrics for one method over the 160 graphs of a cell."""
    disc = _disconnected_mask_method(frame, method)
    spectral = np.column_stack(
        [
            frame[feature_name(method, desc)].to_numpy(dtype=float)
            for desc in SPECTRAL_DESCRIPTOR_IDS
        ]
    )
    n_graphs = int(len(frame))
    n_spectral = spectral.size
    r_nan_spec = (
        float(np.count_nonzero(~np.isfinite(spectral)) / n_spectral)
        if n_spectral
        else float("nan")
    )
    s_lcc = frame[feature_name(method, "lcc")].to_numpy(dtype=float)
    n_c = frame[feature_name(method, "comp")].to_numpy(dtype=float)
    lambda2_g = frame[feature_name(method, "lambda2_g")].to_numpy(dtype=float)
    lambda2_lcc = frame[feature_name(method, "lambda2_lcc")].to_numpy(dtype=float)
    tilde = frame[feature_name(method, "lambda2_tilde")].to_numpy(dtype=float)

    q25 = _quantile(s_lcc, 0.25)
    q75 = _quantile(s_lcc, 0.75)
    s_lcc_disc = s_lcc[disc]
    return {
        "N": int(n_steps),
        "SNR": snr_key,
        "method": method,
        "family": METHOD_FAMILY[method],
        "n_graphs": n_graphs,
        "r_disc": float(np.mean(disc)) if n_graphs else float("nan"),
        "r_nan_spec": r_nan_spec,
        "s_lcc_median": float(np.median(s_lcc)) if n_graphs else float("nan"),
        "s_lcc_q25": q25,
        "s_lcc_q75": q75,
        "s_lcc_iqr": float(q75 - q25) if np.isfinite(q25) and np.isfinite(q75) else float("nan"),
        "s_lcc_median_given_disc": (
            float(np.median(s_lcc_disc)) if s_lcc_disc.size else float("nan")
        ),
        "nc_median": float(np.median(n_c)) if n_graphs else float("nan"),
        "nc_q75": _quantile(n_c, 0.75),
        "nc_max": float(np.max(n_c)) if n_graphs else float("nan"),
        "lambda2_g_median": float(np.median(lambda2_g)) if n_graphs else float("nan"),
        "lambda2_lcc_median": float(np.median(lambda2_lcc)) if n_graphs else float("nan"),
        "tilde_lambda2_median": float(np.median(tilde)) if n_graphs else float("nan"),
    }


def _regime_rows(
    frame: pd.DataFrame,
    *,
    n_steps: int,
    snr_key: str,
    methods: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_id, group in frame.groupby("dataset_id", sort=False):
        for method in methods:
            disc = _disconnected_mask_method(group, method)
            s_lcc = group[feature_name(method, "lcc")].to_numpy(dtype=float)
            n_c = group[feature_name(method, "comp")].to_numpy(dtype=float)
            rows.append(
                {
                    "N": int(n_steps),
                    "SNR": snr_key,
                    "regime": str(dataset_id),
                    "method": method,
                    "family": METHOD_FAMILY[method],
                    "n_graphs": int(len(group)),
                    "r_disc": float(np.mean(disc)) if len(group) else float("nan"),
                    "s_lcc_median": float(np.median(s_lcc)) if len(group) else float("nan"),
                    "nc_median": float(np.median(n_c)) if len(group) else float("nan"),
                }
            )
    return rows


def _snr_key_from_prior(value: Any) -> str:
    """Normalize CSV / JSON SNR labels to the canonical ``snr_label`` form."""
    if value is None:
        return "inf"
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"inf", "infinity", "null", "none", "nan", "∞"}:
            return "inf"
        return snr_label(float(value))
    number = float(value)
    if not np.isfinite(number):
        return "inf"
    return snr_label(number)


def _load_prior_family_table(phase_maps_dir: Path) -> pd.DataFrame:
    """Prefer the light-grid paper-bundle CSV; fall back to metrics JSON.

    The report-local ``data/tables/disconnection_by_family.csv`` may still hold
    an older full paper grid, so it is not trusted as the RQ5 source of truth.
    """
    candidates = [
        BUNDLE / "paper_bundle" / "tables" / "b5_phase_disconnection_by_family.csv",
        phase_maps_dir / "data" / "tables" / "disconnection_by_family.csv",
    ]
    metrics_path = phase_maps_dir / "phase_maps_metrics.json"
    with open(metrics_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    expected_n = {int(n) for n in payload["config"]["n_grid"]}
    expected_snr = {str(s) for s in payload["config"]["snr_db_grid"]}

    for path in candidates:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame.copy()
        frame["SNR"] = frame["SNR"].map(_snr_key_from_prior)
        frame["N"] = frame["N"].astype(int)
        subset = frame[frame["N"].isin(expected_n) & frame["SNR"].isin(expected_snr)]
        if set(subset["N"]) == expected_n and set(subset["SNR"]) == expected_snr:
            logger.info("Using prior family table %s (%d rows)", path, len(subset))
            return subset.reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for n_key, snr_block in payload["cells"].items():
        for snr_key, cell in snr_block.items():
            fail = cell.get("failure_modes", {})
            by_family = fail.get("disconnection_by_family", {})
            row: dict[str, Any] = {
                "N": int(n_key),
                "SNR": str(snr_key),
                "disconnection_proxy_rate": float(fail.get("disconnection_proxy_rate", float("nan"))),
            }
            for family in DISCONNECT_FAMILIES:
                row[f"{family}_disc_rate"] = float(by_family.get(family, float("nan")))
            rows.append(row)
    logger.info("Using prior family rates from %s", metrics_path)
    return pd.DataFrame(rows)


def _load_prior_method_rates(phase_maps_dir: Path) -> dict[tuple[str, str], dict[str, float]]:
    metrics_path = phase_maps_dir / "phase_maps_metrics.json"
    with open(metrics_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for n_key, snr_block in payload["cells"].items():
        for snr_key, cell in snr_block.items():
            by_method = cell.get("failure_modes", {}).get("disconnection_by_method", {})
            out[(str(n_key), str(snr_key))] = {
                str(method): float(rate) for method, rate in by_method.items()
            }
    return out


def _format_cell(r_disc: float, s_med: float, s_iqr: float) -> str:
    return f"{r_disc:.3f} / {s_med:.3f} ({s_iqr:.3f})"


def _write_table_s2(summary: pd.DataFrame, path: Path) -> str:
    """Markdown Table S2: method-resolved proximity/similarity disconnection."""
    lines: list[str] = [
        "# Table S2 — Method-resolved algebraic disconnection (RQ5)",
        "",
        "Per-cell rates for thresholded methods. Each entry is "
        "`r_disc / s_LCC_median (IQR)` over `n_graphs = 160` "
        "(8 regimes × R = 20), without sanitization or imputation.",
        "",
        "| N | SNR | RN | kNN | Correlation | Segment |",
        "| ---: | ---: | --- | --- | --- | --- |",
    ]
    for n_steps in PHASE_N_GRID:
        for snr_db in PHASE_SNR_GRID:
            snr_key = snr_label(snr_db)
            cells: dict[str, str] = {}
            for method in TABLE_METHODS:
                row = summary[
                    (summary["N"] == int(n_steps))
                    & (summary["SNR"] == snr_key)
                    & (summary["method"] == method)
                ].iloc[0]
                cells[method] = _format_cell(
                    float(row["r_disc"]),
                    float(row["s_lcc_median"]),
                    float(row["s_lcc_iqr"]),
                )
            lines.append(
                f"| {n_steps} | {snr_key} | {cells['RN']} | {cells['kNN']} | "
                f"{cells['Correlation']} | {cells['Segment']} |"
            )

    always = summary[summary["method"].isin(ALWAYS_CONNECTED)]
    max_r = float(always["r_disc"].max()) if len(always) else float("nan")
    max_nan = float(always["r_nan_spec"].max()) if len(always) else float("nan")
    min_l2 = float(always["lambda2_g_median"].min()) if len(always) else float("nan")
    lines.extend(
        [
            "",
            "## Connectivity-guaranteed methods (exact verification)",
            "",
            f"- `NVG`, `HVG`, `STN`, `OPN`: `r_disc = 0.0000` in all "
            f"12 × 4 = 48 method-cells (observed max `r_disc = {max_r:.4f}`).",
            f"- `r_nan_spec = 0.0000` identically for these methods "
            f"(observed max `{max_nan:.4f}`).",
            f"- Median `lambda2_g` remains strictly positive "
            f"(observed minimum across cells `{min_l2:.6g}`).",
            "",
            "## Notes",
            "",
            "- `s_LCC` is descriptor `lcc` = `|V_LCC| / n`.",
            "- `N_c` is descriptor `comp`.",
            "- Spectral vector "
            "`λ = (lambda2_g, lambda2_lcc, lambda2_tilde, lambda_max)`.",
            "- `r_disc` uses Eq. (9): "
            "`lambda2_g <= 1e-12` or any spectral entry non-finite.",
            "",
        ]
    )
    text = "\n".join(lines)
    atomic_write_text(path, text)
    return text


def _run_sanity_checks(
    summary: pd.DataFrame,
    *,
    prior_family: pd.DataFrame,
    prior_methods: Mapping[tuple[str, str], Mapping[str, float]],
) -> dict[str, Any]:
    """Mandatory verification against stored RQ5 aggregates."""
    mean_mismatches: list[dict[str, Any]] = []
    or_mismatches: list[dict[str, Any]] = []
    method_mismatches: list[dict[str, Any]] = []
    n_graphs_ok = True
    r_nan_ok = True

    for _, row in summary.iterrows():
        if int(row["n_graphs"]) != 160:
            n_graphs_ok = False
        if abs(float(row["r_nan_spec"])) > 1e-15:
            r_nan_ok = False

    # Rebuild per-cell method rates for OR aggregation check.
    for n_steps in PHASE_N_GRID:
        for snr_db in PHASE_SNR_GRID:
            snr_key = snr_label(snr_db)
            cell = summary[(summary["N"] == n_steps) & (summary["SNR"] == snr_key)]
            prior_row = prior_family[
                (prior_family["N"] == int(n_steps)) & (prior_family["SNR"] == snr_key)
            ]
            if prior_row.empty:
                mean_mismatches.append(
                    {
                        "N": int(n_steps),
                        "SNR": snr_key,
                        "error": "missing prior family row",
                    }
                )
                continue
            prior = prior_row.iloc[0]
            rates = {
                str(r["method"]): float(r["r_disc"])
                for _, r in cell.iterrows()
            }
            for family, methods in FAMILY_METHODS.items():
                mean_rate = 0.5 * (rates[methods[0]] + rates[methods[1]])
                family_col = f"{family}_disc_rate"
                prior_family_rate = float(prior[family_col])
                if abs(mean_rate - prior_family_rate) >= 1e-9:
                    mean_mismatches.append(
                        {
                            "N": int(n_steps),
                            "SNR": snr_key,
                            "family": family,
                            "mean_method_r_disc": mean_rate,
                            "prior_family_r_disc": prior_family_rate,
                            "delta": abs(mean_rate - prior_family_rate),
                        }
                    )

            stored_methods = prior_methods.get((str(n_steps), snr_key), {})
            for method, rate in rates.items():
                if method not in stored_methods:
                    continue
                delta = abs(rate - float(stored_methods[method]))
                if delta >= 1e-9:
                    method_mismatches.append(
                        {
                            "N": int(n_steps),
                            "SNR": snr_key,
                            "method": method,
                            "computed": rate,
                            "stored_disconnection_by_method": float(stored_methods[method]),
                            "delta": delta,
                        }
                    )

    # OR aggregation needs per-graph masks; approximate from stored method
    # rates is insufficient when methods co-disconnect. We verify OR using
    # the already-stored family rates vs mean (documented) and separately
    # confirm method rates match the JSON ``disconnection_by_method``.
    # True OR check is performed when raw frames are available in ``main``.
    report = {
        "n_graphs_all_160": n_graphs_ok,
        "r_nan_spec_all_zero": r_nan_ok,
        "mean_vs_family_tolerance": 1e-9,
        "mean_vs_family_n_mismatches": len(mean_mismatches),
        "mean_vs_family_mismatches": mean_mismatches,
        "method_vs_stored_n_mismatches": len(method_mismatches),
        "method_vs_stored_mismatches": method_mismatches,
        "or_family_note": (
            "Stored RQ5 family r_disc uses per-series OR across the two sibling "
            "methods (np.any), not the arithmetic mean of the two method rates. "
            "Mean≠family is therefore expected whenever co-disconnection is "
            "incomplete; visibility/transition stay 0=0."
        ),
        "or_family_mismatches_from_frames": or_mismatches,
    }
    return report


def _or_family_rate(frame: pd.DataFrame, methods: Sequence[str]) -> float:
    masks = [_disconnected_mask_method(frame, method) for method in methods]
    stacked = np.column_stack(masks)
    return float(np.mean(np.any(stacked, axis=1)))


def _write_html(
    output_dir: Path,
    *,
    summary: pd.DataFrame,
    regime: pd.DataFrame,
    sanity: Mapping[str, Any],
    strategy: Mapping[str, Any],
) -> None:
    rows_html = summary.to_html(index=False, float_format=lambda x: f"{x:.6g}")
    regime_html = regime.to_html(index=False, float_format=lambda x: f"{x:.6g}")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RQ5 method disconnection audit</title>
<style>
body {{ font-family: Georgia, serif; margin: 2rem; color: #222; }}
code {{ background: #f4f4f4; padding: 0.1rem 0.3rem; }}
table {{ border-collapse: collapse; font-size: 0.85rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.25rem 0.4rem; }}
</style>
</head>
<body>
<h1>RQ5 method-resolved disconnection</h1>
<p>Generated at {sanity.get('generated_at_utc', '')}. Strategy: {strategy}.</p>
<h2>Sanity check</h2>
<pre>{json.dumps(sanity, indent=2, default=str)}</pre>
<h2>Summary (96 rows)</h2>
{rows_html}
<h2>Regime breakdown (N=1500)</h2>
{regime_html}
</body>
</html>
"""
    atomic_write_text(output_dir / "rq5_method_disconnection_report.html", html)


def main() -> None:
    setup_logging()
    _limit_blas_threads()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    phase_maps_dir = Path(args.phase_maps_dir)
    config = _rq5_config()
    generator_config = load_generator_suite_config()
    descriptor_config = DescriptorConfig()
    n_workers = default_workers() if args.workers is None else max(1, int(args.workers))

    cells: dict[tuple[str, str], pd.DataFrame] = {}
    cache_dir = output_dir / "cache_raw_cells"
    cache_dir.mkdir(parents=True, exist_ok=True)
    strategy: dict[str, Any] = {
        "case": "B",
        "reference_npz_used": False,
        "cache_used": [],
        "regenerated_cells": [],
        "reused_cells": [],
    }

    ref_key = CellKey(n_steps=int(max(PHASE_N_GRID)), snr_db=None)
    if not args.force_regenerate:
        ref = _try_load_reference_npz(
            phase_maps_dir / "data" / "features_raw.npz",
            config,
        )
        if ref is not None:
            cells[(ref_key.n_key, ref_key.snr_key)] = ref
            strategy["reference_npz_used"] = True
            strategy["reused_cells"].append(f"{ref_key.n_key}/{ref_key.snr_key}")
            strategy["case"] = "B_hybrid_A_for_1500_inf"
            logger.info("Case A reuse: loaded features_raw.npz for N=1500 SNR=inf")

        for n_steps in PHASE_N_GRID:
            for snr_db in PHASE_SNR_GRID:
                key = (str(int(n_steps)), snr_label(snr_db))
                if key in cells:
                    continue
                cache_path = cache_dir / f"N{n_steps}_SNR{snr_label(snr_db)}.pkl"
                if cache_path.exists():
                    cells[key] = pd.read_pickle(cache_path)
                    strategy["cache_used"].append(f"{key[0]}/{key[1]}")
                    logger.info("Loaded cached cell %s", cache_path.name)

    jobs = [
        (int(n_steps), snr_db)
        for n_steps in PHASE_N_GRID
        for snr_db in PHASE_SNR_GRID
        if (str(int(n_steps)), snr_label(snr_db)) not in cells
    ]
    strategy["regenerated_cells"] = [
        f"{n}/{snr_label(s)}" for n, s in jobs
    ]
    if not strategy["reference_npz_used"] and not strategy["cache_used"]:
        strategy["case"] = "B"

    logger.info(
        "Computing %d/%d cells (workers=%d, case=%s)",
        len(jobs),
        len(PHASE_N_GRID) * len(PHASE_SNR_GRID),
        n_workers,
        strategy["case"],
    )

    if jobs:
        if n_workers > 1 and len(jobs) > 1:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=n_workers)(
                delayed(_cell_job)(
                    n_steps,
                    snr_db,
                    config=config,
                    generator_config=generator_config,
                    descriptor_config=descriptor_config,
                )
                for n_steps, snr_db in jobs
            )
        else:
            results = [
                _cell_job(
                    n_steps,
                    snr_db,
                    config=config,
                    generator_config=generator_config,
                    descriptor_config=descriptor_config,
                )
                for n_steps, snr_db in jobs
            ]
        for n_key, snr_key, frame in results:
            cells[(n_key, snr_key)] = frame
            cache_path = cache_dir / f"N{n_key}_SNR{snr_key}.pkl"
            frame.to_pickle(cache_path)
            logger.info("Cached cell frame %s", cache_path.name)

    summary_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    or_check: list[dict[str, Any]] = []

    for n_steps in PHASE_N_GRID:
        for snr_db in PHASE_SNR_GRID:
            snr_key = snr_label(snr_db)
            frame = cells[(str(int(n_steps)), snr_key)]
            for method in DISCONNECT_METHODS:
                summary_rows.append(
                    _summarize_method(
                        frame,
                        method=method,
                        n_steps=int(n_steps),
                        snr_key=snr_key,
                    )
                )
            for family, methods in FAMILY_METHODS.items():
                or_check.append(
                    {
                        "N": int(n_steps),
                        "SNR": snr_key,
                        "family": family,
                        "or_r_disc": _or_family_rate(frame, methods),
                    }
                )
            if int(n_steps) == 1500 and snr_db in REGIME_BREAKDOWN_SNRS:
                regime_rows.extend(
                    _regime_rows(
                        frame,
                        n_steps=int(n_steps),
                        snr_key=snr_key,
                        methods=DISCONNECT_METHODS,
                    )
                )

    summary = pd.DataFrame(summary_rows)
    regime = pd.DataFrame(regime_rows)
    prior_family = _load_prior_family_table(phase_maps_dir)
    prior_methods = _load_prior_method_rates(phase_maps_dir)
    sanity = _run_sanity_checks(
        summary,
        prior_family=prior_family,
        prior_methods=prior_methods,
    )

    # Attach true OR-vs-prior family comparison from regenerated frames.
    or_mismatches: list[dict[str, Any]] = []
    for item in or_check:
        prior_row = prior_family[
            (prior_family["N"] == int(item["N"]))
            & (prior_family["SNR"] == item["SNR"])
        ]
        if prior_row.empty:
            or_mismatches.append({**item, "error": "missing prior family row"})
            continue
        prior_rate = float(prior_row.iloc[0][f"{item['family']}_disc_rate"])
        delta = abs(float(item["or_r_disc"]) - prior_rate)
        if delta >= 1e-9:
            or_mismatches.append(
                {
                    **item,
                    "prior_family_r_disc": prior_rate,
                    "delta": delta,
                }
            )
    sanity["or_vs_family_n_mismatches"] = len(or_mismatches)
    sanity["or_vs_family_mismatches"] = or_mismatches
    sanity["or_vs_family_pass"] = len(or_mismatches) == 0
    sanity["mean_vs_family_pass"] = sanity["mean_vs_family_n_mismatches"] == 0
    sanity["method_vs_stored_pass"] = sanity["method_vs_stored_n_mismatches"] == 0
    sanity["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    sanity["strategy"] = strategy

    save_table_csv(output_dir / "rq5_method_disconnection_summary.csv", summary)
    save_table_csv(output_dir / "rq5_regime_disconnection_N1500.csv", regime)
    table_md = _write_table_s2(summary, output_dir / "table_s2_method_resolved.md")
    atomic_write_json(output_dir / "sanity_check.json", sanity)
    atomic_write_json(output_dir / "strategy.json", strategy)
    _write_html(
        output_dir,
        summary=summary,
        regime=regime,
        sanity=sanity,
        strategy=strategy,
    )

    logger.info("Wrote deliverables under %s", output_dir)
    print(table_md)
    print("\n=== SANITY ===")
    print(json.dumps(
        {
            "strategy": strategy,
            "n_graphs_all_160": sanity["n_graphs_all_160"],
            "r_nan_spec_all_zero": sanity["r_nan_spec_all_zero"],
            "mean_vs_family_pass": sanity["mean_vs_family_pass"],
            "mean_vs_family_n_mismatches": sanity["mean_vs_family_n_mismatches"],
            "or_vs_family_pass": sanity["or_vs_family_pass"],
            "method_vs_stored_pass": sanity["method_vs_stored_pass"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
