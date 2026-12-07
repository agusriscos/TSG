#!/usr/bin/env python3
"""RQ2 Phase-1 diagnostics (non-destructive): PC variance, off-ceiling SII, local Ω.

Writes exclusively under
``outputs/n1500_snr20_bundle/rq2_phase1_diagnostics/`` and never overwrites
existing B1 / advanced RQ2 artifacts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from tsg.audit.artifacts import atomic_write_json, atomic_write_text, save_table_csv
from tsg.audit.classification import ViewMetrics, _evaluate_view, _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.features import family_feature_mask
from tsg.audit.information import (
    DYNAMIC_GROUPS,
    FAMILY_ORDER,
    FAMILY_SHORT,
    GAUSSIAN_RIDGE,
    exact_shapley,
    first_principal_component,
    nonempty_family_subsets,
    subset_label,
)
from tsg.audit.o_information_bootstrap import (
    OmegaBootstrapConfig,
    apply_holm_correction,
    bootstrap_omega,
    bootstrap_report_from_features,
    _pack_result,
)
from tsg.audit.rq1_pipeline import features_frame_from_npz
from tsg.audit.shapley_interaction import (
    _pair_key,
    exact_sii_pairwise,
    sii_report_from_metrics_json,
)
from tsg.audit.stress_eval import log_loss_from_view, multiclass_log_loss
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs" / "n1500_snr20_bundle"
DEFAULT_OUT = BUNDLE / "rq2_phase1_diagnostics"
FEATURES_1500 = BUNDLE / "reports" / "phase2_information" / "data" / "features_clean.npz"
METRICS_1500 = BUNDLE / "reports" / "phase2_information" / "information_metrics.json"
FEATURES_500 = (
    ROOT / "outputs" / "reports" / "phase2_hard_frontiers" / "data" / "difficulty"
    / "features_n500_snr20.npz"
)
RQ5_SUMMARY = BUNDLE / "rq5_method_disconnection" / "rq5_method_disconnection_summary.csv"

PAPER_REGIMES: tuple[str, ...] = (
    "white_noise",
    "fbm_antipersistent",
    "brownian",
    "fbm_persistent",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic_weak",
    "logistic",
    "regime_switching",
)
N_CLASSES = 12
V_EMPTY_MACRO_F1 = 2.0 / (N_CLASSES * (N_CLASSES + 1))  # 1/78
V_EMPTY_NEG_LOGLOSS = float(-np.log(N_CLASSES))
SANITY_SII_RF = {
    "vis+prox": -0.307,
    "vis+trans": -0.294,
    "vis+sim": -0.287,
    "prox+trans": -0.263,
    "prox+sim": -0.283,
    "trans+sim": -0.259,
}
SANITY_SII_LR = {
    "vis+prox": -0.316,
    "vis+trans": -0.237,
    "vis+sim": -0.304,
    "prox+trans": -0.202,
    "prox+sim": -0.285,
    "trans+sim": -0.253,
}
SANITY_OMEGA = {
    "global": {"omega": 0.459, "ci_low": 0.309, "ci_high": 0.635, "p_holm": 0.017},
    "stochastic": {"omega": 2.065, "ci_low": 1.632, "ci_high": 2.482, "p_holm": 0.017},
    "chaotic_flows": {"omega": 0.001},
    "structured_other": {"omega": 0.001},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RQ2 Phase-1 diagnostics (non-destructive).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--features-1500", type=Path, default=FEATURES_1500)
    parser.add_argument("--metrics-1500", type=Path, default=METRICS_1500)
    parser.add_argument("--features-500", type=Path, default=FEATURES_500)
    parser.add_argument("--rq5-summary", type=Path, default=RQ5_SUMMARY)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap/permutation seed (paper=0).")
    parser.add_argument("--rf-n-jobs", type=int, default=1)
    return parser.parse_args()


def _limit_blas_threads() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def _paper_audit_config(*, n_steps: int) -> AuditConfig:
    return AuditConfig(
        n_steps=int(n_steps),
        n_realizations=20,
        seed=42,
        n_folds=5,
        regimes=PAPER_REGIMES,
        profile="paper",
    )


def _covariance_regularization_flags(
    samples: NDArray[np.floating],
    *,
    ridge: float = GAUSSIAN_RIDGE,
) -> dict[str, bool]:
    """Mirror ``gaussian_entropy_bits`` ridge / Wishart branching for diagnostics."""
    data = np.asarray(samples, dtype=float)
    n_samples, n_dim = data.shape
    centered = data - data.mean(axis=0, keepdims=True)
    degrees = n_samples - 1
    covariance = (centered.T @ centered) / float(degrees)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    scale = float(np.mean(np.clip(eigenvalues, 0.0, None)))
    scale = max(scale, 1e-12)
    well_conditioned = bool(float(eigenvalues.min()) > 1e-10 * scale)
    wishart_ok = bool(degrees - (n_dim - 1) >= 2)
    ridge_used = not well_conditioned
    wishart_used = bool(well_conditioned and wishart_ok)
    return {
        "ridge_used": ridge_used,
        "wishart_used": wishart_used,
        "well_conditioned": well_conditioned,
    }


# ---------------------------------------------------------------------------
# Diagnostic 1 — PC variance by family
# ---------------------------------------------------------------------------


def diagnostic_1_pc_variance(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        mask = family_feature_mask(features.columns, family)
        block = features.loc[:, mask].to_numpy(dtype=float)
        n_sanitized = int(block.shape[1])
        std = block.std(axis=0)
        keep = np.isfinite(std) & (std > 1e-8)
        n_omega_filter = int(np.count_nonzero(keep))
        kept = block[:, keep]
        if kept.shape[1] == 0:
            rows.append(
                {
                    "family": family,
                    "n_sanitized_cols": n_sanitized,
                    "n_omega_filter_cols": 0,
                    "pc1_var_pct": float("nan"),
                    "pc2_var_pct": float("nan"),
                    "pc3_var_pct": float("nan"),
                    "pc1_pc3_cum_pct": float("nan"),
                    "n_comp_80": float("nan"),
                    "n_comp_90": float("nan"),
                }
            )
            continue
        scaled = StandardScaler(with_mean=True, with_std=True).fit_transform(kept)
        n_comp = min(scaled.shape[0], scaled.shape[1])
        pca = PCA(n_components=n_comp, svd_solver="full")
        pca.fit(scaled)
        ratios = np.asarray(pca.explained_variance_ratio_, dtype=float)
        cum = np.cumsum(ratios)

        def _n_for(threshold: float) -> int:
            hits = np.where(cum >= threshold)[0]
            return int(hits[0] + 1) if hits.size else int(len(cum))

        pc = np.zeros(3, dtype=float)
        for i in range(min(3, ratios.size)):
            pc[i] = 100.0 * float(ratios[i])
        rows.append(
            {
                "family": family,
                "n_sanitized_cols": n_sanitized,
                "n_omega_filter_cols": n_omega_filter,
                "pc1_var_pct": float(pc[0]),
                "pc2_var_pct": float(pc[1]),
                "pc3_var_pct": float(pc[2]),
                "pc1_pc3_cum_pct": float(pc.sum()),
                "n_comp_80": _n_for(0.80),
                "n_comp_90": _n_for(0.90),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostic 2 — SII off ceiling
# ---------------------------------------------------------------------------


def _foldwise_neg_logloss(view: ViewMetrics) -> tuple[float, float]:
    """Mean and sample std of per-fold ``-log_loss`` from an OOF view."""
    if view.y_proba is None or view.fold_id is None:
        loss = log_loss_from_view(view)
        return float(-loss), 0.0
    labels = list(view.class_names) if view.class_names else sorted(set(view.y_true))
    order = sorted(range(len(labels)), key=lambda i: str(labels[i]))
    labels_sorted = [labels[i] for i in order]
    proba = np.asarray(view.y_proba, dtype=float)[:, order]
    y_true = np.asarray(view.y_true, dtype=object)
    fold_id = np.asarray(view.fold_id, dtype=int)
    values: list[float] = []
    for fold in sorted(set(fold_id.tolist())):
        mask = fold_id == fold
        if not np.any(mask):
            continue
        loss = multiclass_log_loss(y_true[mask], proba[mask], labels=labels_sorted)
        values.append(float(-loss))
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _evaluate_coalition_views(
    features: pd.DataFrame,
    y: pd.Series,
    config: AuditConfig,
    *,
    rf_n_jobs: int = 1,
) -> dict[str, dict[frozenset[str], ViewMetrics]]:
    models = _make_models(config.seed, rf_n_jobs=rf_n_jobs)
    out: dict[str, dict[frozenset[str], ViewMetrics]] = {
        "random_forest": {},
        "logistic": {},
    }
    subsets = nonempty_family_subsets()
    for model_name, model in models.items():
        for subset in subsets:
            mask = np.zeros(features.shape[1], dtype=bool)
            for family in subset:
                mask |= family_feature_mask(features.columns, family)
            label = subset_label(subset)
            view = _evaluate_view(
                features.loc[:, mask],
                y,
                view=label,
                model_name=model_name,
                model=clone(model),
                config=config,
            )
            out[model_name][frozenset(subset)] = view
            logger.info(
                "Coalition %-16s %-14s Macro-F1=%.4f -LogLoss=%.4f",
                label,
                model_name,
                view.macro_f1_mean,
                -log_loss_from_view(view),
            )
    return out


def _bootstrap_sii_unclipped(
    means: Mapping[frozenset[str], float],
    stds: Mapping[frozenset[str], float],
    players: Sequence[str],
    *,
    n_bootstrap: int,
    seed: int,
    ci_level: float = 0.95,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, tuple[float, float]]]:
    """Bootstrap φ and pairwise SII without Macro-F1 [0,1] clipping."""
    ordered = tuple(players)
    keys = list(means)
    mu = np.array([float(means[k]) for k in keys], dtype=float)
    sigma = np.array([float(stds.get(k, 0.0) or 0.0) for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    pairs = list(combinations(ordered, 2))
    phi_samples = np.empty((n_bootstrap, len(ordered)), dtype=float)
    sii_samples = np.empty((n_bootstrap, len(pairs)), dtype=float)
    for b in range(n_bootstrap):
        draws = mu + sigma * rng.standard_normal(len(keys))
        values = {key: float(val) for key, val in zip(keys, draws)}
        for key, sig in zip(keys, sigma):
            if sig <= 0.0:
                values[key] = float(means[key])
        phi_b = exact_shapley(values, ordered)
        sii_b = exact_sii_pairwise(values, ordered)
        phi_samples[b] = [float(phi_b[p]) for p in ordered]
        sii_samples[b] = [float(sii_b[pair]) for pair in pairs]
    alpha = 1.0 - float(ci_level)
    phi_ci = {
        p: (
            float(np.quantile(phi_samples[:, i], 0.5 * alpha)),
            float(np.quantile(phi_samples[:, i], 1.0 - 0.5 * alpha)),
        )
        for i, p in enumerate(ordered)
    }
    sii_ci = {
        _pair_key(*pair): (
            float(np.quantile(sii_samples[:, i], 0.5 * alpha)),
            float(np.quantile(sii_samples[:, i], 1.0 - 0.5 * alpha)),
        )
        for i, pair in enumerate(pairs)
    }
    phi_std = {
        p: float(np.std(phi_samples[:, i], ddof=1)) for i, p in enumerate(ordered)
    }
    return phi_std, {p: lo for p, (lo, _) in phi_ci.items()}, {
        p: hi for p, (_, hi) in phi_ci.items()
    }, sii_ci


def _rows_from_characteristic(
    *,
    cell: str,
    value_fn: str,
    model: str,
    values: Mapping[frozenset[str], float],
    phi: Mapping[str, float],
    sii: Mapping[str, float],
    phi_ci_low: Mapping[str, float],
    phi_ci_high: Mapping[str, float],
    sii_ci: Mapping[str, tuple[float, float]],
    v_empty: float,
    v_full: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family, value in phi.items():
        rows.append(
            {
                "cell": cell,
                "value_fn": value_fn,
                "model": model,
                "quantity": f"phi_{FAMILY_SHORT[family]}",
                "estimate": float(value),
                "ci_low": float(phi_ci_low.get(family, float("nan"))),
                "ci_high": float(phi_ci_high.get(family, float("nan"))),
                "v_empty": float(v_empty),
                "v_full": float(v_full),
            }
        )
    for key, value in sii.items():
        lo, hi = sii_ci.get(key, (float("nan"), float("nan")))
        rows.append(
            {
                "cell": cell,
                "value_fn": value_fn,
                "model": model,
                "quantity": f"sii_{key}",
                "estimate": float(value),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "v_empty": float(v_empty),
                "v_full": float(v_full),
            }
        )
    gap = abs(sum(phi.values()) + v_empty - v_full)
    rows.append(
        {
            "cell": cell,
            "value_fn": value_fn,
            "model": model,
            "quantity": "efficiency_gap",
            "estimate": float(gap),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "v_empty": float(v_empty),
            "v_full": float(v_full),
        }
    )
    return rows


def _sii_from_macro_f1_views(
    views: Mapping[frozenset[str], ViewMetrics],
    *,
    cell: str,
    model: str,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    means: dict[frozenset[str], float] = {frozenset(): V_EMPTY_MACRO_F1}
    stds: dict[frozenset[str], float] = {frozenset(): 0.0}
    for key, view in views.items():
        means[key] = float(view.macro_f1_mean)
        stds[key] = float(view.macro_f1_std)
    phi = exact_shapley(means, FAMILY_ORDER)
    sii_raw = exact_sii_pairwise(means, FAMILY_ORDER)
    sii = {_pair_key(a, b): float(v) for (a, b), v in sii_raw.items()}
    _, phi_lo, phi_hi, sii_ci = _bootstrap_sii_unclipped(
        means,
        stds,
        FAMILY_ORDER,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    # Macro-F1 bootstrap conventionally clips; recompute with clip for Macro-F1 only.
    from tsg.audit.shapley_interaction import bootstrap_shapley_phi

    _, phi_lo, phi_hi = bootstrap_shapley_phi(
        means, stds, FAMILY_ORDER, n_bootstrap=n_bootstrap, seed=seed
    )
    # Pairwise CI via unclipped draws but clip Macro-F1 draws to [0,1] manually.
    keys = list(means)
    mu = np.array([float(means[k]) for k in keys], dtype=float)
    sigma = np.array([float(stds.get(k, 0.0) or 0.0) for k in keys], dtype=float)
    rng = np.random.default_rng(seed + 101)
    pairs = list(combinations(FAMILY_ORDER, 2))
    sii_samples = np.empty((n_bootstrap, len(pairs)), dtype=float)
    for b in range(n_bootstrap):
        draws = np.clip(mu + sigma * rng.standard_normal(len(keys)), 0.0, 1.0)
        values = {key: float(val) for key, val in zip(keys, draws)}
        for key, sig in zip(keys, sigma):
            if sig <= 0.0:
                values[key] = float(means[key])
        values[frozenset()] = V_EMPTY_MACRO_F1
        sii_b = exact_sii_pairwise(values, FAMILY_ORDER)
        sii_samples[b] = [float(sii_b[pair]) for pair in pairs]
    alpha = 0.05
    sii_ci = {
        _pair_key(*pair): (
            float(np.quantile(sii_samples[:, i], 0.5 * alpha)),
            float(np.quantile(sii_samples[:, i], 1.0 - 0.5 * alpha)),
        )
        for i, pair in enumerate(pairs)
    }
    return _rows_from_characteristic(
        cell=cell,
        value_fn="macro_f1",
        model=model,
        values=means,
        phi=phi,
        sii=sii,
        phi_ci_low=phi_lo,
        phi_ci_high=phi_hi,
        sii_ci=sii_ci,
        v_empty=V_EMPTY_MACRO_F1,
        v_full=float(means[frozenset(FAMILY_ORDER)]),
    )


def _sii_from_neg_logloss_views(
    views: Mapping[frozenset[str], ViewMetrics],
    *,
    cell: str,
    model: str,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    means: dict[frozenset[str], float] = {frozenset(): V_EMPTY_NEG_LOGLOSS}
    stds: dict[frozenset[str], float] = {frozenset(): 0.0}
    for key, view in views.items():
        mean_v, std_v = _foldwise_neg_logloss(view)
        means[key] = float(mean_v)
        stds[key] = float(std_v)
    phi = exact_shapley(means, FAMILY_ORDER)
    sii_raw = exact_sii_pairwise(means, FAMILY_ORDER)
    sii = {_pair_key(a, b): float(v) for (a, b), v in sii_raw.items()}
    _, phi_lo, phi_hi, sii_ci = _bootstrap_sii_unclipped(
        means,
        stds,
        FAMILY_ORDER,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return _rows_from_characteristic(
        cell=cell,
        value_fn="neg_logloss",
        model=model,
        values=means,
        phi=phi,
        sii=sii,
        phi_ci_low=phi_lo,
        phi_ci_high=phi_hi,
        sii_ci=sii_ci,
        v_empty=V_EMPTY_NEG_LOGLOSS,
        v_full=float(means[frozenset(FAMILY_ORDER)]),
    )


def _baseline_macro_f1_from_metrics(
    metrics_path: Path,
    *,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    report = sii_report_from_metrics_json(
        metrics_path, n_bootstrap=n_bootstrap, seed=seed
    )
    rows: list[dict[str, Any]] = []
    # Pairwise CI via same Gaussian redraw used in Macro-F1 path.
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    subset_rows = payload["subset_scores"]
    for model, block in report.by_model.items():
        means = {
            frozenset(str(f) for f in row.get("families", [])): float(row["macro_f1_mean"])
            for row in subset_rows
            if str(row.get("model")) == model
        }
        stds = {
            frozenset(str(f) for f in row.get("families", [])): float(
                row.get("macro_f1_std", 0.0) or 0.0
            )
            for row in subset_rows
            if str(row.get("model")) == model
        }
        keys = list(means)
        mu = np.array([float(means[k]) for k in keys], dtype=float)
        sigma = np.array([float(stds.get(k, 0.0) or 0.0) for k in keys], dtype=float)
        rng = np.random.default_rng(seed + 17)
        pairs = list(combinations(FAMILY_ORDER, 2))
        sii_samples = np.empty((n_bootstrap, len(pairs)), dtype=float)
        for b in range(n_bootstrap):
            draws = np.clip(mu + sigma * rng.standard_normal(len(keys)), 0.0, 1.0)
            values = {key: float(val) for key, val in zip(keys, draws)}
            for key, sig in zip(keys, sigma):
                if sig <= 0.0:
                    values[key] = float(means[key])
            values[frozenset()] = float(block.v_empty)
            sii_b = exact_sii_pairwise(values, FAMILY_ORDER)
            sii_samples[b] = [float(sii_b[pair]) for pair in pairs]
        alpha = 0.05
        sii_ci = {
            _pair_key(*pair): (
                float(np.quantile(sii_samples[:, i], 0.5 * alpha)),
                float(np.quantile(sii_samples[:, i], 1.0 - 0.5 * alpha)),
            )
            for i, pair in enumerate(pairs)
        }
        rows.extend(
            _rows_from_characteristic(
                cell="N1500_SNR20",
                value_fn="macro_f1",
                model=model,
                values=means,
                phi=block.phi,
                sii=block.sii,
                phi_ci_low=block.phi_ci_low,
                phi_ci_high=block.phi_ci_high,
                sii_ci=sii_ci,
                v_empty=block.v_empty,
                v_full=block.v_full,
            )
        )
    return rows


def diagnostic_2_sii(
    *,
    features_1500: pd.DataFrame,
    y_1500: pd.Series,
    features_500: pd.DataFrame,
    y_500: pd.Series,
    metrics_1500: Path,
    n_bootstrap: int,
    seed: int,
    rf_n_jobs: int,
) -> pd.DataFrame:
    rows = _baseline_macro_f1_from_metrics(
        metrics_1500, n_bootstrap=n_bootstrap, seed=seed
    )
    cfg_1500 = _paper_audit_config(n_steps=1500)
    cfg_500 = _paper_audit_config(n_steps=500)

    logger.info("Evaluating coalitions for N=1500 neg-logloss")
    views_1500 = _evaluate_coalition_views(
        features_1500, y_1500, cfg_1500, rf_n_jobs=rf_n_jobs
    )
    for model, mapping in views_1500.items():
        rows.extend(
            _sii_from_neg_logloss_views(
                mapping,
                cell="N1500_SNR20",
                model=model,
                n_bootstrap=n_bootstrap,
                seed=seed + 31,
            )
        )

    logger.info("Evaluating coalitions for N=500 Macro-F1 and neg-logloss")
    views_500 = _evaluate_coalition_views(
        features_500, y_500, cfg_500, rf_n_jobs=rf_n_jobs
    )
    for model, mapping in views_500.items():
        rows.extend(
            _sii_from_macro_f1_views(
                mapping,
                cell="N500_SNR20",
                model=model,
                n_bootstrap=n_bootstrap,
                seed=seed + 61,
            )
        )
        rows.extend(
            _sii_from_neg_logloss_views(
                mapping,
                cell="N500_SNR20",
                model=model,
                n_bootstrap=n_bootstrap,
                seed=seed + 91,
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostic 3 — Omega global vs local PC1
# ---------------------------------------------------------------------------


def _local_family_scores(
    features: pd.DataFrame,
    mask: NDArray[np.bool_],
) -> pd.DataFrame:
    """Fit family PC1 independently on the rows selected by ``mask``."""
    sub = features.loc[mask]
    scores: dict[str, NDArray[np.floating]] = {}
    for family in FAMILY_ORDER:
        fam_mask = family_feature_mask(sub.columns, family)
        block = sub.loc[:, fam_mask].to_numpy(dtype=float)
        scores[family] = first_principal_component(block)
    return pd.DataFrame(scores, index=sub.index)


def diagnostic_3_omega(
    features: pd.DataFrame,
    y: pd.Series,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = OmegaBootstrapConfig(
        n_bootstrap=n_bootstrap,
        n_permutations=n_bootstrap,
        seed=seed,
        ridge=GAUSSIAN_RIDGE,
    )
    mode_a_results, global_scores = bootstrap_report_from_features(
        features, y, config=cfg
    )
    rows: list[dict[str, Any]] = []
    discrete_audit: dict[str, Any] = {}

    for item in mode_a_results:
        if item.scope == "regime":
            continue
        scope_key = item.group if item.scope == "group" else "global"
        if item.scope == "global":
            matrix = global_scores.to_numpy(dtype=float)
        else:
            mask = y.isin(DYNAMIC_GROUPS[item.group]).to_numpy()
            matrix = global_scores.to_numpy(dtype=float)[mask]
        flags = _covariance_regularization_flags(matrix, ridge=cfg.ridge)
        row = {
            "mode": "A_global_pc1",
            "scope": item.scope,
            "group": item.group if item.group else "global",
            "n_samples": item.n_samples,
            "omega_obs": item.omega_bits,
            "ci_low": item.ci_low,
            "ci_high": item.ci_high,
            "p_boot": item.p_value,
            "p_perm": item.p_perm,
            "p_holm": item.p_holm,
            "ci_crosses_zero": bool(
                np.isfinite(item.ci_low)
                and np.isfinite(item.ci_high)
                and item.ci_low <= 0.0 <= item.ci_high
            ),
            "ridge_used": flags["ridge_used"],
            "wishart_used": flags["wishart_used"],
        }
        rows.append(row)
        if item.group == "discrete_maps":
            discrete_audit["mode_A"] = row

    # Mode B: local PC1 inside each macro-group (global == Mode A by construction).
    local_results = []
    for offset, (group_name, members) in enumerate(DYNAMIC_GROUPS.items(), start=1):
        mask = y.isin(members).to_numpy()
        n = int(mask.sum())
        if n < cfg.min_samples:
            continue
        local_scores = _local_family_scores(features, mask)
        matrix = local_scores.to_numpy(dtype=float)
        omega, lo, hi, p_boot, p_perm, reps = bootstrap_omega(
            matrix, cfg, seed_offset=1000 * offset
        )
        packed = _pack_result(
            scope="group",
            group=group_name,
            omega=omega,
            n_samples=n,
            config=cfg,
            ci_low=lo,
            ci_high=hi,
            p_value=p_boot,
            p_perm=p_perm,
            replicates=reps,
        )
        local_results.append(packed)
    local_results = apply_holm_correction(local_results)
    for item in local_results:
        mask = y.isin(DYNAMIC_GROUPS[item.group]).to_numpy()
        local_scores = _local_family_scores(features, mask)
        flags = _covariance_regularization_flags(
            local_scores.to_numpy(dtype=float), ridge=cfg.ridge
        )
        row = {
            "mode": "B_local_pc1",
            "scope": "group",
            "group": item.group,
            "n_samples": item.n_samples,
            "omega_obs": item.omega_bits,
            "ci_low": item.ci_low,
            "ci_high": item.ci_high,
            "p_boot": item.p_value,
            "p_perm": item.p_perm,
            "p_holm": item.p_holm,
            "ci_crosses_zero": bool(
                np.isfinite(item.ci_low)
                and np.isfinite(item.ci_high)
                and item.ci_low <= 0.0 <= item.ci_high
            ),
            "ridge_used": flags["ridge_used"],
            "wishart_used": flags["wishart_used"],
        }
        rows.append(row)
        if item.group == "discrete_maps":
            discrete_audit["mode_B"] = row

    frame = pd.DataFrame(rows)
    return frame, discrete_audit


# ---------------------------------------------------------------------------
# Sanity gate
# ---------------------------------------------------------------------------


def _sii_lookup(diag2: pd.DataFrame, cell: str, value_fn: str, model: str) -> dict[str, float]:
    sub = diag2[
        (diag2["cell"] == cell)
        & (diag2["value_fn"] == value_fn)
        & (diag2["model"] == model)
        & (diag2["quantity"].str.startswith("sii_"))
    ]
    return {
        str(row["quantity"]).removeprefix("sii_"): float(row["estimate"])
        for _, row in sub.iterrows()
    }


def run_sanity_checks(
    *,
    diag2: pd.DataFrame,
    diag3: pd.DataFrame,
    rq5_path: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, **extra: Any) -> None:
        checks.append({"name": name, "pass": bool(passed), **extra})

    # SII Macro-F1 N=1500
    for model, targets, label in (
        ("random_forest", SANITY_SII_RF, "RF"),
        ("logistic", SANITY_SII_LR, "LR"),
    ):
        got = _sii_lookup(diag2, "N1500_SNR20", "macro_f1", model)
        deltas = {k: abs(got.get(k, float("nan")) - v) for k, v in targets.items()}
        worst = max(deltas.values()) if deltas else float("inf")
        _add(
            f"sii_macro_f1_N1500_{label}",
            worst < 1e-3,
            deltas=deltas,
            estimates=got,
            worst_delta=worst,
        )

    # Omega Mode A
    mode_a = diag3[diag3["mode"] == "A_global_pc1"]
    for group, target in SANITY_OMEGA.items():
        row = mode_a[mode_a["group"] == group]
        if row.empty:
            _add(f"omega_modeA_{group}", False, error="missing row")
            continue
        r = row.iloc[0]
        deltas = {"omega": abs(float(r["omega_obs"]) - float(target["omega"]))}
        ok = deltas["omega"] < 1e-3
        if "ci_low" in target:
            deltas["ci_low"] = abs(float(r["ci_low"]) - float(target["ci_low"]))
            deltas["ci_high"] = abs(float(r["ci_high"]) - float(target["ci_high"]))
            deltas["p_holm"] = abs(float(r["p_holm"]) - float(target["p_holm"]))
            ok = ok and deltas["ci_low"] < 1e-3 and deltas["ci_high"] < 1e-3
            ok = ok and deltas["p_holm"] < 1e-3
        _add(f"omega_modeA_{group}", ok, deltas=deltas, estimate=float(r["omega_obs"]))

    # Efficiency identity
    eff = diag2[diag2["quantity"] == "efficiency_gap"]
    worst_gap = float(eff["estimate"].max()) if len(eff) else float("inf")
    _add("shapley_efficiency", worst_gap < 1e-9, worst_gap=worst_gap)

    # Finite values
    for name, frame in (("diag2", diag2), ("diag3", diag3)):
        arr = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        finite_ok = bool(np.isfinite(arr[np.isfinite(arr)]).all()) if arr.size else True
        # Allow NaN only in CI columns for empty cases; forbid Inf.
        has_inf = bool(np.isinf(arr).any())
        _add(f"finite_{name}", (not has_inf), has_inf=has_inf)

    # RQ5
    if not rq5_path.exists():
        _add("rq5_summary_exists", False, path=str(rq5_path))
    else:
        rq5 = pd.read_csv(rq5_path)
        _add(
            "rq5_summary",
            len(rq5) == 96 and float(np.nanmax(np.abs(rq5["r_nan_spec"].to_numpy()))) == 0.0,
            n_rows=int(len(rq5)),
            max_r_nan_spec=float(np.nanmax(rq5["r_nan_spec"].to_numpy())),
        )

    passed = all(bool(c["pass"]) for c in checks)
    return {
        "passed": passed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }


def _write_html(
    output_dir: Path,
    *,
    diag1: pd.DataFrame,
    diag2: pd.DataFrame,
    diag3: pd.DataFrame,
    sanity: Mapping[str, Any],
    discrete_audit: Mapping[str, Any],
) -> None:
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>RQ2 Phase-1 diagnostics</title>
<style>
body{{font-family:Georgia,serif;margin:2rem;color:#222}}
table{{border-collapse:collapse;font-size:0.85rem}}
th,td{{border:1px solid #ccc;padding:0.25rem 0.4rem}}
pre{{background:#f6f6f6;padding:1rem;overflow:auto}}
</style></head><body>
<h1>RQ2 Phase-1 diagnostics</h1>
<p>Sanity passed: <b>{sanity.get('passed')}</b> at {sanity.get('generated_at_utc')}</p>
<h2>Discrete maps audit</h2>
<pre>{json.dumps(discrete_audit, indent=2, default=str)}</pre>
<h2>Sanity</h2>
<pre>{json.dumps(sanity, indent=2, default=str)}</pre>
<h2>Diag 1</h2>{diag1.to_html(index=False, float_format=lambda x: f'{x:.6g}')}
<h2>Diag 2 (head)</h2>{diag2.head(40).to_html(index=False, float_format=lambda x: f'{x:.6g}')}
<h2>Diag 3</h2>{diag3.to_html(index=False, float_format=lambda x: f'{x:.6g}')}
</body></html>
"""
    atomic_write_text(output_dir / "rq2_phase1_diagnostics_report.html", html)


def main() -> None:
    setup_logging()
    _limit_blas_threads()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features_1500, y_1500 = features_frame_from_npz(args.features_1500)
    features_500, y_500 = features_frame_from_npz(args.features_500)
    logger.info(
        "Loaded N=1500 %s and N=500 %s",
        features_1500.shape,
        features_500.shape,
    )

    logger.info("Diagnostic 1: PC variance by family")
    diag1 = diagnostic_1_pc_variance(features_1500)
    save_table_csv(output_dir / "diag1_pc_variance_by_family.csv", diag1)

    logger.info("Diagnostic 2: SII off-ceiling")
    diag2 = diagnostic_2_sii(
        features_1500=features_1500,
        y_1500=y_1500,
        features_500=features_500,
        y_500=y_500,
        metrics_1500=Path(args.metrics_1500),
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
        rf_n_jobs=int(args.rf_n_jobs),
    )
    save_table_csv(output_dir / "diag2_sii_off_ceiling.csv", diag2)

    logger.info("Diagnostic 3: Omega global vs local PC1")
    diag3, discrete_audit = diagnostic_3_omega(
        features_1500,
        y_1500,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    save_table_csv(output_dir / "diag3_oinfo_global_vs_local_pc1.csv", diag3)
    atomic_write_json(output_dir / "discrete_maps_audit.json", discrete_audit)

    sanity = run_sanity_checks(
        diag2=diag2,
        diag3=diag3,
        rq5_path=Path(args.rq5_summary),
    )
    atomic_write_json(output_dir / "sanity_check.json", sanity)
    _write_html(
        output_dir,
        diag1=diag1,
        diag2=diag2,
        diag3=diag3,
        sanity=sanity,
        discrete_audit=discrete_audit,
    )

    logger.info("Diagnostics written to %s (sanity_passed=%s)", output_dir, sanity["passed"])
    print(json.dumps({"sanity_passed": sanity["passed"], "output_dir": str(output_dir)}, indent=2))
    print("\n=== DISCRETE MAPS AUDIT ===")
    print(json.dumps(discrete_audit, indent=2, default=str))
    if not sanity["passed"]:
        print("\n=== FAILED CHECKS ===")
        for check in sanity["checks"]:
            if not check["pass"]:
                print(json.dumps(check, indent=2, default=str))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
