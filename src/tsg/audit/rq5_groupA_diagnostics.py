"""Group-A spectral identity and matched-cardinality diagnostics for RQ5.

Reuses the cached cell matrices and the published unsupervised sanitization
from :mod:`tsg.audit.rq5_causal_controls`. No manuscript files are written.
"""

from __future__ import annotations

import logging
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from tsg.audit.artifacts import atomic_write_json, save_table_csv
from tsg.audit.config import AuditConfig
from tsg.audit.rq5_causal_controls import (
    GROUP_A,
    MODELS,
    PAPER_TOPOLOGICAL_IDS,
    RQ5_N_GRID,
    RQ5_SNR_GRID,
    SPECTRAL_4,
    make_rq5_phase_config,
    quartet_key,
    round_half_up,
    score_feature_frame,
    select_columns,
    snr_key_from_stored,
    snr_label,
)
from tsg.audit.phase_maps import _limit_blas_threads

logger = logging.getLogger(__name__)

IDENTITY_EPS: float = 1e-12
# Variable topological types once connectivity constants are set aside.
VARIABLE_TOPO_IDS: tuple[str, ...] = (
    "c_avg",
    "e_glob",
    "assortativity_r",
    "cv_k",
    "h_pk",
    "skew_k",
    "l_lcc",
    "d_lcc",
)
CONSTANT_TOPO_IDS: tuple[str, ...] = ("comp", "lcc")
CANONICAL_TOPO_PAIR: tuple[str, ...] = ("c_avg", "h_pk")
SPECTRAL_2_UNIQUE: tuple[str, ...] = ("lambda2_g", "lambda_max")
FIEDLER_TRIPLE: tuple[str, ...] = ("lambda2_g", "lambda2_lcc", "lambda2_tilde")

SUBGROUP_A1: tuple[str, ...] = ("NVG", "HVG")
SUBGROUP_A2: tuple[str, ...] = ("STN", "OPN")
SUBGROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A", GROUP_A),
    ("A1_visibility", SUBGROUP_A1),
    ("A2_transition", SUBGROUP_A2),
)

DEFAULT_CACHE = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "reports"
    / "rq5_causal_controls"
)
PRIMARY_N: int = 1500


def cell_npz(cache_dir: Path, n_steps: int, snr_db: float | None) -> Path:
    """Path of one cached raw feature matrix."""
    return Path(cache_dir) / "cells" / f"N{int(n_steps)}_SNR{snr_label(snr_db)}.npz"


def load_raw_cell(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the unsanitized feature matrix for algebraic identity checks."""
    payload = np.load(path, allow_pickle=True)
    frame = pd.DataFrame(
        np.asarray(payload["X"], dtype=float),
        columns=[str(name) for name in payload["feature_names"]],
    )
    labels = pd.Series(list(payload["y"]), name="regime")
    return frame, labels


def load_clean_cell(path: Path, audit: AuditConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Load one cell and apply the published unsupervised column screen."""
    from tsg.audit.rq5_causal_controls import load_cached_cell

    return load_cached_cell(path, audit)


def _method_of(column: str) -> str:
    parts = str(column).split("__")
    return parts[-2] if len(parts) >= 3 else ""


def _descriptor_of(column: str) -> str:
    parts = str(column).split("__")
    return parts[-1] if parts else ""


def active_descriptor_types(
    columns: Iterable[str],
    methods: Iterable[str],
    descriptors: Iterable[str],
) -> list[str]:
    """Return descriptor ids that retain at least one column after sanitization."""
    method_set = set(methods)
    descriptor_set = set(descriptors)
    present: set[str] = set()
    for column in columns:
        if _method_of(column) in method_set and _descriptor_of(column) in descriptor_set:
            present.add(_descriptor_of(column))
    return [desc for desc in descriptors if desc in present]


def fiedler_identity_table(
    cache_dir: Path,
    *,
    n_grid: Sequence[int] = RQ5_N_GRID,
    snr_grid: Sequence[float | None] = RQ5_SNR_GRID,
    methods: Sequence[str] = GROUP_A,
) -> pd.DataFrame:
    """Maximum absolute Fiedler-copy differences on raw Group-A descriptors."""
    rows: list[dict[str, Any]] = []
    for n_steps in n_grid:
        for snr_db in snr_grid:
            frame, _labels = load_raw_cell(cell_npz(cache_dir, int(n_steps), snr_db))
            for method in methods:
                g = select_columns(frame.columns, (method,), ("lambda2_g",))
                lcc = select_columns(frame.columns, (method,), ("lambda2_lcc",))
                tilde = select_columns(frame.columns, (method,), ("lambda2_tilde",))
                if len(g) != 1 or len(lcc) != 1 or len(tilde) != 1:
                    raise RuntimeError(f"Missing Fiedler columns for {method} at N={n_steps}")
                g_vals = frame[g[0]].to_numpy(dtype=float)
                lcc_vals = frame[lcc[0]].to_numpy(dtype=float)
                tilde_vals = frame[tilde[0]].to_numpy(dtype=float)
                max_g_lcc = float(np.nanmax(np.abs(g_vals - lcc_vals)))
                max_g_tilde = float(np.nanmax(np.abs(g_vals - tilde_vals)))
                rows.append(
                    {
                        "N": int(n_steps),
                        "SNR": snr_label(snr_db),
                        "method": method,
                        "max_abs_lambda2_g_minus_lcc": max_g_lcc,
                        "max_abs_lambda2_g_minus_tilde": max_g_tilde,
                        "identity_g_lcc": bool(max_g_lcc < IDENTITY_EPS),
                        "identity_g_tilde": bool(max_g_tilde < IDENTITY_EPS),
                        "n_graphs": int(len(frame)),
                    }
                )
    return pd.DataFrame(rows).sort_values(["N", "SNR", "method"]).reset_index(drop=True)


def active_columns_table(
    cache_dir: Path,
    audit: AuditConfig,
    *,
    n_steps: int = PRIMARY_N,
    snr_grid: Sequence[float | None] = RQ5_SNR_GRID,
    methods: Sequence[str] = GROUP_A,
) -> pd.DataFrame:
    """List sanitized topological and spectral columns that survive per method."""
    rows: list[dict[str, Any]] = []
    for snr_db in snr_grid:
        clean, _labels = load_clean_cell(cell_npz(cache_dir, n_steps, snr_db), audit)
        for method in methods:
            topo_cols = select_columns(clean.columns, (method,), PAPER_TOPOLOGICAL_IDS)
            spec_cols = select_columns(clean.columns, (method,), SPECTRAL_4)
            topo_types = [_descriptor_of(col) for col in topo_cols]
            spec_types = [_descriptor_of(col) for col in spec_cols]
            fiedler_active = [desc for desc in FIEDLER_TRIPLE if desc in spec_types]
            fiedler_present = bool(fiedler_active)
            unique_labels: list[str] = []
            if fiedler_present:
                unique_labels.append("lambda2_family")
            if "lambda_max" in spec_types:
                unique_labels.append("lambda_max")
            rows.append(
                {
                    "N": int(n_steps),
                    "SNR": snr_label(snr_db),
                    "method": method,
                    "topo_active_columns": "|".join(topo_cols),
                    "topo_active_types": "|".join(topo_types),
                    "n_topo_columns": int(len(topo_cols)),
                    "n_topo_types": int(len(topo_types)),
                    "spec_active_columns": "|".join(spec_cols),
                    "spec_active_types": "|".join(spec_types),
                    "n_spec_columns": int(len(spec_cols)),
                    "n_fiedler_copies": int(len(fiedler_active)),
                    "n_unique_spectral_types": int(len(unique_labels)),
                    "unique_spectral_types": "|".join(unique_labels),
                }
            )
    return pd.DataFrame(rows).sort_values(["SNR", "method"]).reset_index(drop=True)


def _score_descriptor_set(
    clean: pd.DataFrame,
    labels: pd.Series,
    audit: AuditConfig,
    methods: Sequence[str],
    descriptors: Sequence[str],
    view: str,
) -> list[dict[str, Any]]:
    columns = select_columns(clean.columns, methods, descriptors)
    subset = clean.loc[:, columns]
    rows = score_feature_frame(subset, labels, audit, view)
    for row in rows:
        row["n_requested_types"] = int(len(descriptors))
        row["n_methods"] = int(len(methods))
        row["active_types"] = "|".join(
            active_descriptor_types(subset.columns, methods, descriptors)
        )
    return rows


def spectral_decomposition_table(
    cache_dir: Path,
    audit: AuditConfig,
    *,
    n_grid: Sequence[int] = (PRIMARY_N,),
    snr_grid: Sequence[float | None] = RQ5_SNR_GRID,
    methods: Sequence[str] = GROUP_A,
    group_name: str = "A",
) -> pd.DataFrame:
    """Score Spectral-4, Spectral-2 unique, lambda2-only and lambda_max-only."""
    variants: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("spectral_4", SPECTRAL_4),
        ("spectral_2_unique", SPECTRAL_2_UNIQUE),
        ("lambda2_g_only", ("lambda2_g",)),
        ("lambda_max_only", ("lambda_max",)),
    )
    rows: list[dict[str, Any]] = []
    for n_steps in n_grid:
        for snr_db in snr_grid:
            clean, labels = load_clean_cell(cell_npz(cache_dir, int(n_steps), snr_db), audit)
            for view, descriptors in variants:
                for row in _score_descriptor_set(
                    clean, labels, audit, methods, descriptors, view
                ):
                    row["N"] = int(n_steps)
                    row["SNR"] = snr_label(snr_db)
                    row["group"] = group_name
                    rows.append(row)
            logger.info(
                "Spectral decomposition scored N=%s SNR=%s group=%s",
                n_steps,
                snr_label(snr_db),
                group_name,
            )
    frame = pd.DataFrame(rows)
    frame["SNR"] = frame["SNR"].map(snr_key_from_stored)
    return frame.sort_values(["N", "SNR", "group", "view", "model"]).reset_index(drop=True)


def _variable_topo_types(clean: pd.DataFrame, methods: Sequence[str]) -> list[str]:
    """Active variable topological types after unsupervised sanitization."""
    return active_descriptor_types(clean.columns, methods, VARIABLE_TOPO_IDS)


def topo2_exhaustive_table(
    cache_dir: Path,
    audit: AuditConfig,
    *,
    n_steps: int = PRIMARY_N,
    snr_grid: Sequence[float | None] = RQ5_SNR_GRID,
    methods: Sequence[str] = GROUP_A,
    group_name: str = "A",
    spectral_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Enumerate every active Topo-2 pair and summarize against Spectral-2 unique."""
    long_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    spectral_ref = spectral_reference
    if spectral_ref is None:
        spectral_ref = spectral_decomposition_table(
            cache_dir,
            audit,
            n_grid=(n_steps,),
            snr_grid=snr_grid,
            methods=methods,
            group_name=group_name,
        )
    for snr_db in snr_grid:
        snr_key = snr_label(snr_db)
        clean, labels = load_clean_cell(cell_npz(cache_dir, n_steps, snr_db), audit)
        topo_types = _variable_topo_types(clean, methods)
        pairs = tuple(combinations(topo_types, 2))
        logger.info(
            "Topo-2 enumeration N=%s SNR=%s group=%s types=%s pairs=%d",
            n_steps,
            snr_key,
            group_name,
            topo_types,
            len(pairs),
        )
        pair_scores: dict[str, dict[str, float]] = {model: {} for model in MODELS}
        for pair in pairs:
            key = quartet_key(pair)
            for row in _score_descriptor_set(clean, labels, audit, methods, pair, "topo2"):
                long_rows.append(
                    {
                        "N": int(n_steps),
                        "SNR": snr_key,
                        "group": group_name,
                        "pair": key,
                        "model": row["model"],
                        "macro_f1_mean": float(row["macro_f1_mean"]),
                        "macro_f1_std": float(row["macro_f1_std"]),
                        "accuracy_mean": float(row["accuracy_mean"]),
                        "n_features_clean": int(row["n_features_clean"]),
                        "is_canonical": key == quartet_key(CANONICAL_TOPO_PAIR),
                    }
                )
                pair_scores[str(row["model"])][key] = float(row["macro_f1_mean"])
        for model in MODELS:
            values = np.asarray(list(pair_scores[model].values()), dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                median = q25 = q75 = iqr = vmin = vmax = float("nan")
                n_pairs = 0
                pct = float("nan")
            else:
                q25, median, q75 = np.percentile(finite, [25, 50, 75])
                iqr = float(q75 - q25)
                vmin = float(np.min(finite))
                vmax = float(np.max(finite))
                n_pairs = int(finite.size)
            spec = spectral_ref.loc[
                (spectral_ref["N"] == int(n_steps))
                & (spectral_ref["SNR"].map(snr_key_from_stored) == snr_key)
                & (spectral_ref["group"] == group_name)
                & (spectral_ref["view"] == "spectral_2_unique")
                & (spectral_ref["model"] == model)
            ]
            if len(spec) != 1:
                raise RuntimeError(
                    f"Missing Spectral-2 unique for {group_name} N={n_steps} SNR={snr_key}/{model}"
                )
            spectral_f1 = float(spec["macro_f1_mean"].iloc[0])
            spectral_n = int(spec["n_features_clean"].iloc[0])
            if finite.size:
                pct = float(100.0 * np.mean(finite > spectral_f1))
            else:
                pct = float("nan")
            canon_key = quartet_key(CANONICAL_TOPO_PAIR)
            canonical_f1 = float(pair_scores[model].get(canon_key, float("nan")))
            summary_rows.append(
                {
                    "N": int(n_steps),
                    "SNR": snr_key,
                    "group": group_name,
                    "model": model,
                    "n_active_topo_types": int(len(topo_types)),
                    "active_topo_types": "|".join(topo_types),
                    "n_pairs": n_pairs,
                    "topo2_median": float(median),
                    "topo2_q25": float(q25),
                    "topo2_q75": float(q75),
                    "topo2_iqr": float(iqr),
                    "topo2_min": float(vmin),
                    "topo2_max": float(vmax),
                    "spectral2_macro_f1": spectral_f1,
                    "spectral2_n_features": spectral_n,
                    "gap_median": float(median) - spectral_f1,
                    "pct_pairs_gt_spectral2": pct,
                    "canonical_pair": canon_key,
                    "canonical_macro_f1": canonical_f1,
                    "gap_canonical": canonical_f1 - spectral_f1,
                }
            )
    long_frame = pd.DataFrame(long_rows)
    summary = pd.DataFrame(summary_rows)
    if not long_frame.empty:
        long_frame["SNR"] = long_frame["SNR"].map(snr_key_from_stored)
        long_frame = long_frame.sort_values(["N", "SNR", "group", "model", "pair"]).reset_index(
            drop=True
        )
    summary["SNR"] = summary["SNR"].map(snr_key_from_stored)
    summary = summary.sort_values(["N", "SNR", "group", "model"]).reset_index(drop=True)
    return long_frame, summary


def family_breakdown_table(
    cache_dir: Path,
    audit: AuditConfig,
    *,
    n_steps: int = PRIMARY_N,
    snr_grid: Sequence[float | None] = RQ5_SNR_GRID,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Visibility versus Transition: Topo-all, Topo-2, and spectral variants."""
    spectral_parts: list[pd.DataFrame] = []
    topo2_long_parts: list[pd.DataFrame] = []
    topo2_summary_parts: list[pd.DataFrame] = []
    topo_all_rows: list[dict[str, Any]] = []
    for group_name, methods in SUBGROUPS:
        spectral = spectral_decomposition_table(
            cache_dir,
            audit,
            n_grid=(n_steps,),
            snr_grid=snr_grid,
            methods=methods,
            group_name=group_name,
        )
        spectral_parts.append(spectral)
        if group_name == "A":
            continue
        long_scores, summary = topo2_exhaustive_table(
            cache_dir,
            audit,
            n_steps=n_steps,
            snr_grid=snr_grid,
            methods=methods,
            group_name=group_name,
            spectral_reference=spectral,
        )
        topo2_long_parts.append(long_scores)
        topo2_summary_parts.append(summary)
        for snr_db in snr_grid:
            clean, labels = load_clean_cell(cell_npz(cache_dir, n_steps, snr_db), audit)
            for row in _score_descriptor_set(
                clean, labels, audit, methods, PAPER_TOPOLOGICAL_IDS, "topo_all"
            ):
                row["N"] = int(n_steps)
                row["SNR"] = snr_label(snr_db)
                row["group"] = group_name
                topo_all_rows.append(row)
    spectral_all = pd.concat(spectral_parts, ignore_index=True)
    topo2_long = (
        pd.concat(topo2_long_parts, ignore_index=True) if topo2_long_parts else pd.DataFrame()
    )
    topo2_summary = (
        pd.concat(topo2_summary_parts, ignore_index=True)
        if topo2_summary_parts
        else pd.DataFrame()
    )
    topo_all = pd.DataFrame(topo_all_rows)
    if not topo_all.empty:
        topo_all["SNR"] = topo_all["SNR"].map(snr_key_from_stored)
    # Combined gap table for the two families.
    gap_rows: list[dict[str, Any]] = []
    for group_name, _methods in (("A1_visibility", SUBGROUP_A1), ("A2_transition", SUBGROUP_A2)):
        for snr_db in snr_grid:
            snr_key = snr_label(snr_db)
            for model in MODELS:
                topo = topo_all.loc[
                    (topo_all["group"] == group_name)
                    & (topo_all["SNR"] == snr_key)
                    & (topo_all["model"] == model)
                ]
                spec2 = spectral_all.loc[
                    (spectral_all["group"] == group_name)
                    & (spectral_all["SNR"] == snr_key)
                    & (spectral_all["view"] == "spectral_2_unique")
                    & (spectral_all["model"] == model)
                ]
                lam2 = spectral_all.loc[
                    (spectral_all["group"] == group_name)
                    & (spectral_all["SNR"] == snr_key)
                    & (spectral_all["view"] == "lambda2_g_only")
                    & (spectral_all["model"] == model)
                ]
                lmax = spectral_all.loc[
                    (spectral_all["group"] == group_name)
                    & (spectral_all["SNR"] == snr_key)
                    & (spectral_all["view"] == "lambda_max_only")
                    & (spectral_all["model"] == model)
                ]
                topo2 = topo2_summary.loc[
                    (topo2_summary["group"] == group_name)
                    & (topo2_summary["SNR"] == snr_key)
                    & (topo2_summary["model"] == model)
                ]
                if any(frame.empty or len(frame) != 1 for frame in (topo, spec2, lam2, lmax, topo2)):
                    raise RuntimeError(
                        f"Incomplete family breakdown for {group_name} SNR={snr_key}/{model}"
                    )
                topo_f1 = float(topo["macro_f1_mean"].iloc[0])
                spec2_f1 = float(spec2["macro_f1_mean"].iloc[0])
                topo2_med = float(topo2["topo2_median"].iloc[0])
                gap_rows.append(
                    {
                        "N": int(n_steps),
                        "SNR": snr_key,
                        "group": group_name,
                        "model": model,
                        "topo_all": topo_f1,
                        "topo_all_n_features": int(topo["n_features_clean"].iloc[0]),
                        "topo2_median": topo2_med,
                        "topo2_iqr": float(topo2["topo2_iqr"].iloc[0]),
                        "topo2_n_pairs": int(topo2["n_pairs"].iloc[0]),
                        "spectral2": spec2_f1,
                        "spectral2_n_features": int(spec2["n_features_clean"].iloc[0]),
                        "lambda2_g_only": float(lam2["macro_f1_mean"].iloc[0]),
                        "lambda2_g_n_features": int(lam2["n_features_clean"].iloc[0]),
                        "lambda_max_only": float(lmax["macro_f1_mean"].iloc[0]),
                        "lambda_max_n_features": int(lmax["n_features_clean"].iloc[0]),
                        "gap_topo_all_minus_spectral2": topo_f1 - spec2_f1,
                        "gap_topo2_median_minus_spectral2": topo2_med - spec2_f1,
                        "pct_topo2_gt_spectral2": float(topo2["pct_pairs_gt_spectral2"].iloc[0]),
                    }
                )
    gaps = pd.DataFrame(gap_rows).sort_values(["group", "model", "SNR"]).reset_index(drop=True)
    return spectral_all, topo2_summary, gaps


def eigenvalue_regime_medians(
    cache_dir: Path,
    *,
    n_steps: int = PRIMARY_N,
    snr_grid: Sequence[float | None] = (None, 10.0, 0.0),
) -> pd.DataFrame:
    """Median raw ``lambda2_g`` and ``lambda_max`` by regime for Visibility/Transition."""
    rows: list[dict[str, Any]] = []
    for snr_db in snr_grid:
        frame, labels = load_raw_cell(cell_npz(cache_dir, n_steps, snr_db))
        for group_name, methods in (
            ("A1_visibility", SUBGROUP_A1),
            ("A2_transition", SUBGROUP_A2),
        ):
            for method in methods:
                for descriptor in ("lambda2_g", "lambda_max"):
                    columns = select_columns(frame.columns, (method,), (descriptor,))
                    if len(columns) != 1:
                        continue
                    values = frame[columns[0]].to_numpy(dtype=float)
                    for regime in sorted(set(str(v) for v in labels.tolist())):
                        mask = labels.to_numpy() == regime
                        block = values[mask]
                        rows.append(
                            {
                                "N": int(n_steps),
                                "SNR": snr_label(snr_db),
                                "group": group_name,
                                "method": method,
                                "descriptor": descriptor,
                                "regime": regime,
                                "median": float(np.nanmedian(block)),
                                "n": int(np.isfinite(block).sum()),
                            }
                        )
    return pd.DataFrame(rows).sort_values(
        ["group", "method", "descriptor", "regime", "SNR"]
    ).reset_index(drop=True)


def run_groupA_diagnostics(
    output_dir: Path | str,
    *,
    cache_dir: Path | str | None = None,
    include_short_n_if_fast: bool = True,
) -> dict[str, Any]:
    """Execute the four Group-A checks and write ``groupA_diag_*.csv`` tables."""
    _limit_blas_threads()
    out = Path(output_dir)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir is not None else out
    config = make_rq5_phase_config()
    audit = config.audit

    identity = fiedler_identity_table(cache)
    active = active_columns_table(cache, audit)
    save_table_csv(tables / "groupA_diag_fiedler_identity.csv", identity)
    save_table_csv(tables / "groupA_diag_active_columns.csv", active)

    started = time.perf_counter()
    spectral_a = spectral_decomposition_table(
        cache, audit, n_grid=(PRIMARY_N,), methods=GROUP_A, group_name="A"
    )
    elapsed_primary = time.perf_counter() - started
    n_grid: tuple[int, ...] = (PRIMARY_N,)
    if include_short_n_if_fast and elapsed_primary < 60.0:
        extra = (500, 1000)
        spectral_extra = spectral_decomposition_table(
            cache, audit, n_grid=extra, methods=GROUP_A, group_name="A"
        )
        spectral_a = pd.concat([spectral_a, spectral_extra], ignore_index=True)
        n_grid = (500, 1000, PRIMARY_N)
        logger.info(
            "Primary spectral block took %.1fs; extended Check 2 to N=%s",
            elapsed_primary,
            extra,
        )
    else:
        logger.info("Primary spectral block took %.1fs; keeping N=1500 only", elapsed_primary)
    save_table_csv(tables / "groupA_diag_spectral_decomposition.csv", spectral_a)

    topo2_long, topo2_summary = topo2_exhaustive_table(
        cache,
        audit,
        n_steps=PRIMARY_N,
        methods=GROUP_A,
        group_name="A",
        spectral_reference=spectral_a.loc[spectral_a["N"] == PRIMARY_N],
    )
    save_table_csv(tables / "groupA_diag_topo2_pairs.csv", topo2_long)
    save_table_csv(tables / "groupA_diag_topo2_summary.csv", topo2_summary)

    family_spectral, family_topo2, family_gaps = family_breakdown_table(cache, audit)
    # Avoid rewriting Group-A spectral rows; keep family tables focused.
    family_spectral = family_spectral.loc[family_spectral["group"] != "A"].reset_index(drop=True)
    save_table_csv(tables / "groupA_diag_family_spectral.csv", family_spectral)
    save_table_csv(tables / "groupA_diag_family_topo2_summary.csv", family_topo2)
    save_table_csv(tables / "groupA_diag_family_gaps.csv", family_gaps)

    eigs = eigenvalue_regime_medians(cache)
    save_table_csv(tables / "groupA_diag_eigenvalue_regime_medians.csv", eigs)

    identity_ok = bool(identity["identity_g_lcc"].all() and identity["identity_g_tilde"].all())
    payload = {
        "identity_holds": identity_ok,
        "identity_eps": IDENTITY_EPS,
        "check2_n_grid": list(n_grid),
        "check2_primary_seconds": elapsed_primary,
        "canonical_topo_pair": list(CANONICAL_TOPO_PAIR),
        "tables": sorted(path.name for path in tables.glob("groupA_diag_*.csv")),
    }
    atomic_write_json(tables / "groupA_diag_meta.json", payload)
    logger.info("Group-A diagnostics written under %s", tables)
    return payload
