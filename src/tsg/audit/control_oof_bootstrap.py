"""Paired, regime-stratified bootstrap of out-of-fold Shapley interactions.

The sixteen coalitions are fit once (stratified 5-fold, seed 42). Bootstrap
draws resample the same trajectory indices inside every regime and reuse
those indices on every coalition. The N=1500 matrix must reproduce the
published full-coalition Macro-F1 before any interval is stored.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from tsg.audit.classification import _make_models
from tsg.audit.control_common import (
    FEATURES_N1500,
    FEATURES_N500,
    PUBLISHED_SII,
    refuse_primary_cache,
    write_control_html,
)
from tsg.audit.features import family_feature_mask
from tsg.audit.information import (
    FAMILY_ORDER,
    FAMILY_SHORT,
    exact_shapley,
    nonempty_family_subsets,
)
from tsg.audit.manuscript_figure5 import round_half_up
from tsg.audit.rq1_pipeline import features_frame_from_npz
from tsg.audit.shapley_interaction import exact_sii_pairwise
from tsg.audit.stress_eval import multiclass_log_loss

logger = logging.getLogger(__name__)

V_EMPTY_MACRO_F1 = 2.0 / (12.0 * 13.0)
V_EMPTY_NEG_LOGLOSS = float(-np.log(12.0))
FULL_RF_TARGET = 0.9294492544
FULL_LR_TARGET = 0.9306084656
N_BOOTSTRAP = 1000
N_FOLDS = 5
SEED = 42


@dataclass(frozen=True)
class OofBootstrapConfig:
    """Configuration for the paired OOF bootstrap."""

    output_dir: Path
    features_n1500: Path = FEATURES_N1500
    features_n500: Path = FEATURES_N500
    published_sii: Path = PUBLISHED_SII
    n_bootstrap: int = N_BOOTSTRAP
    n_folds: int = N_FOLDS
    seed: int = SEED
    rf_n_jobs: int = 1


def assert_primary_full_scores(rf_macro_f1: float, lr_macro_f1: float) -> None:
    """Require the N=1500 full coalition to be the published 20 dB panel.

    Parameters
    ----------
    rf_macro_f1, lr_macro_f1
        Fold-mean Macro-F1 of the full coalition.
    """
    rf_rounded = f"{round_half_up(float(rf_macro_f1), 4):.4f}"
    lr_rounded = f"{round_half_up(float(lr_macro_f1), 4):.4f}"
    if rf_rounded != "0.9294" or abs(float(rf_macro_f1) - FULL_RF_TARGET) > 1e-4:
        raise AssertionError(
            f"N=1500 RF full Macro-F1 is {rf_macro_f1:.6f} "
            f"(rounded {rf_rounded}), not the 20 dB primary value 0.9294"
        )
    if lr_rounded != "0.9306" or abs(float(lr_macro_f1) - FULL_LR_TARGET) > 1e-4:
        raise AssertionError(
            f"N=1500 LR full Macro-F1 is {lr_macro_f1:.6f} "
            f"(rounded {lr_rounded}), not the 20 dB primary value 0.9306"
        )


def stratified_resample_indices(
    labels: np.ndarray,
    regimes: tuple[str, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw every regime with replacement, preserving its sample count.

    Parameters
    ----------
    labels
        Regime label of each row.
    regimes
        Regime order. The draw is concatenated in this order.
    rng
        NumPy generator. One call consumes one stratified sample.
    """
    parts: list[np.ndarray] = []
    for regime in regimes:
        idx = np.flatnonzero(labels == regime)
        if idx.size == 0:
            raise ValueError(f"Regime {regime!r} is missing from the panel")
        parts.append(rng.choice(idx, size=int(idx.size), replace=True))
    return np.concatenate(parts)


def _oof_fit(
    frame: pd.DataFrame,
    labels: np.ndarray,
    model,
    regimes: tuple[str, ...],
    *,
    n_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit one coalition and return row-aligned predictions and fold-mean F1."""
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n_rows = int(labels.size)
    n_classes = len(regimes)
    pred = np.empty(n_rows, dtype=object)
    proba = np.zeros((n_rows, n_classes), dtype=float)
    fold_scores: list[float] = []
    matrix = frame.to_numpy(dtype=float)
    label_index = {name: i for i, name in enumerate(regimes)}
    for train_idx, test_idx in splitter.split(matrix, labels):
        fitted = clone(model)
        fitted.fit(matrix[train_idx], labels[train_idx])
        pred[test_idx] = fitted.predict(matrix[test_idx])
        raw = fitted.predict_proba(matrix[test_idx])
        class_names = [str(name) for name in fitted.named_steps["clf"].classes_]
        aligned = np.zeros((test_idx.size, n_classes), dtype=float)
        for column, name in enumerate(class_names):
            aligned[:, label_index[name]] = raw[:, column]
        proba[test_idx] = aligned
        fold_scores.append(
            float(
                f1_score(
                    labels[test_idx],
                    pred[test_idx],
                    average="macro",
                    labels=list(regimes),
                    zero_division=0,
                )
            )
        )
    return pred, proba, float(np.mean(fold_scores))


def _metric(
    labels: np.ndarray,
    pred: np.ndarray,
    proba: np.ndarray,
    indices: np.ndarray,
    regimes: tuple[str, ...],
    quantity: str,
) -> float:
    y = labels[indices]
    if quantity == "macro_f1":
        return float(
            f1_score(
                y,
                pred[indices],
                average="macro",
                labels=list(regimes),
                zero_division=0,
            )
        )
    # sklearn.metrics.log_loss reads probability columns in lexicographic
    # label order even when ``labels`` is passed in another order.
    order = sorted(range(len(regimes)), key=lambda i: str(regimes[i]))
    labels_sorted = [regimes[i] for i in order]
    return float(
        -multiclass_log_loss(
            y,
            proba[np.ix_(indices, order)],
            labels=labels_sorted,
        )
    )


class OofPairedBootstrap:
    """Fit every coalition once and bootstrap trajectory indices."""

    def __init__(self, config: OofBootstrapConfig) -> None:
        self.config = config

    def run(self) -> pd.DataFrame:
        """Write interval tables. The N=1500 assert runs before the bootstrap."""
        config = self.config
        output = refuse_primary_cache(config.output_dir)
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        panels = (
            ("N1500_SNR20", config.features_n1500, True),
            ("N500_SNR20", config.features_n500, False),
        )
        rows: list[dict[str, object]] = []
        for cell, path, primary in panels:
            rows.extend(self._one_panel(cell, path, primary=primary))
        frame = pd.DataFrame(rows)
        if config.published_sii.is_file():
            published = pd.read_csv(config.published_sii)
            published = published.rename(
                columns={
                    "estimate": "parametric_estimate",
                    "ci_low": "parametric_ci_low",
                    "ci_high": "parametric_ci_high",
                }
            )
            frame = frame.merge(
                published[
                    [
                        "cell",
                        "value_fn",
                        "model",
                        "quantity",
                        "parametric_estimate",
                        "parametric_ci_low",
                        "parametric_ci_high",
                    ]
                ],
                left_on=["cell", "quantity_name", "model", "quantity_key"],
                right_on=["cell", "value_fn", "model", "quantity"],
                how="left",
            )
        sii = frame.loc[frame["statistic"] == "sii"].copy()
        sii["strictly_negative"] = sii["ci_high"] < 0.0
        out = tables / "oof_paired_bootstrap.csv"
        frame.to_csv(out, index=False)
        sii.to_csv(tables / "oof_paired_sii.csv", index=False)
        n_sii = int(len(sii))
        n_negative = int(sii["strictly_negative"].sum())
        payload = {
            "n_bootstrap": config.n_bootstrap,
            "n_folds": config.n_folds,
            "seed": config.seed,
            "bootstrap": "stratified_by_regime_with_replacement",
            "n_sii_intervals": n_sii,
            "n_sii_strictly_negative": n_negative,
            "all_sii_intervals_strictly_negative": bool(n_negative == n_sii and n_sii > 0),
        }
        (tables / "oof_paired_bootstrap.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        figure = _figure(sii)
        figure_path = output / "figures" / "oof_sii_intervals.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=150)
        png = figure_path.read_bytes()
        plt.close(figure)
        write_control_html(
            output / "report.html",
            title="Paired OOF bootstrap of Shapley interactions",
            paragraphs=[
                "Coalitions were fit once. Each bootstrap draw resamples "
                "R=20 trajectories with replacement inside each regime and "
                "reuses those indices on all 16 coalitions.",
                (
                    f"{n_negative} of {n_sii} SII intervals are strictly negative."
                ),
            ],
            tables={"SII intervals": sii},
            figure_png=png,
            slug="oof_bootstrap",
        )
        logger.info(
            "Paired OOF bootstrap: %d/%d SII intervals strictly negative",
            n_negative,
            n_sii,
        )
        return frame

    def _one_panel(self, cell: str, path: Path, *, primary: bool) -> list[dict[str, object]]:
        config = self.config
        features, labels = features_frame_from_npz(path)
        y = labels.astype(str).to_numpy()
        counts = pd.Series(y).value_counts()
        if int(counts.min()) != 20 or int(counts.size) != 12:
            raise AssertionError(
                f"{cell} is not a balanced 12 x 20 panel: {counts.to_dict()}"
            )
        regimes = tuple(str(name) for name in features_regimes(path, y))
        models = _make_models(config.seed, rf_n_jobs=config.rf_n_jobs)
        subsets = nonempty_family_subsets()
        stored: dict[str, dict[frozenset[str], tuple[np.ndarray, np.ndarray, float]]] = {}
        for model_name, model in models.items():
            stored[model_name] = {}
            full_mask = np.ones(features.shape[1], dtype=bool)
            pred, proba, fold_mean = _oof_fit(
                features.loc[:, full_mask],
                y,
                model,
                regimes,
                n_folds=config.n_folds,
                seed=config.seed,
            )
            stored[model_name][frozenset(FAMILY_ORDER)] = (pred, proba, fold_mean)
            logger.info("%s %s full fold-mean Macro-F1=%.6f", cell, model_name, fold_mean)
        if primary:
            assert_primary_full_scores(
                stored["random_forest"][frozenset(FAMILY_ORDER)][2],
                stored["logistic"][frozenset(FAMILY_ORDER)][2],
            )
            logger.info("N=1500 full-coalition assert passed (20 dB primary panel)")
        for model_name, model in models.items():
            for subset in subsets:
                key = frozenset(subset)
                if key in stored[model_name]:
                    continue
                mask = np.zeros(features.shape[1], dtype=bool)
                for family in subset:
                    mask |= family_feature_mask(features.columns, family)
                if not bool(mask.any()):
                    raise RuntimeError(f"{cell} {subset} has no columns")
                pred, proba, fold_mean = _oof_fit(
                    features.loc[:, mask],
                    y,
                    model,
                    regimes,
                    n_folds=config.n_folds,
                    seed=config.seed,
                )
                stored[model_name][key] = (pred, proba, fold_mean)
                logger.info(
                    "%s %s %s fold-mean Macro-F1=%.4f",
                    cell,
                    model_name,
                    "+".join(subset),
                    fold_mean,
                )
        return _bootstrap_panel(
            cell,
            y,
            regimes,
            stored,
            n_bootstrap=config.n_bootstrap,
            seed=config.seed,
        )


def features_regimes(path: Path, labels: np.ndarray) -> tuple[str, ...]:
    """Regime order stored in the NPZ, restricted to labels that occur."""
    payload = np.load(path, allow_pickle=True)
    if "regime_names" in payload.files:
        stored = tuple(str(v) for v in payload["regime_names"].tolist())
        present = [name for name in stored if name in set(labels.tolist())]
        if len(present) == len(set(labels.tolist())):
            return tuple(present)
    return tuple(dict.fromkeys(labels.tolist()))


def _bootstrap_panel(
    cell: str,
    labels: np.ndarray,
    regimes: tuple[str, ...],
    stored: dict[str, dict[frozenset[str], tuple[np.ndarray, np.ndarray, float]]],
    *,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, object]]:
    logging.getLogger("tsg.audit.shapley_interaction").setLevel(logging.WARNING)
    rng = np.random.default_rng(seed)
    quantities = (
        ("macro_f1", V_EMPTY_MACRO_F1),
        ("neg_logloss", V_EMPTY_NEG_LOGLOSS),
    )
    point_values: dict[tuple[str, str], dict[frozenset[str], float]] = {}
    samples: dict[tuple[str, str, str], np.ndarray] = {}
    for model_name in stored:
        for quantity, empty in quantities:
            point = {frozenset(): empty}
            for key, (pred, proba, _fold_mean) in stored[model_name].items():
                point[key] = _metric(
                    labels, pred, proba, np.arange(labels.size), regimes, quantity
                )
            point_values[(model_name, quantity)] = point
            sii_point = exact_sii_pairwise(point, FAMILY_ORDER)
            for family in FAMILY_ORDER:
                samples[(model_name, quantity, f"phi_{FAMILY_SHORT[family]}")] = np.empty(
                    n_bootstrap
                )
            for pair in sii_point:
                left, right = pair
                samples[
                    (model_name, quantity, f"sii_{FAMILY_SHORT[left]}+{FAMILY_SHORT[right]}")
                ] = np.empty(n_bootstrap)
    draws = [
        stratified_resample_indices(labels, regimes, rng) for _ in range(n_bootstrap)
    ]
    for draw, indices in enumerate(draws):
        for model_name, coalitions in stored.items():
            for quantity, empty in quantities:
                values = {frozenset(): empty}
                for key, (pred, proba, _fold_mean) in coalitions.items():
                    values[key] = _metric(labels, pred, proba, indices, regimes, quantity)
                phi = exact_shapley(values, FAMILY_ORDER)
                sii = exact_sii_pairwise(values, FAMILY_ORDER)
                for family in FAMILY_ORDER:
                    samples[(model_name, quantity, f"phi_{FAMILY_SHORT[family]}")][draw] = phi[
                        family
                    ]
                for (left, right), value in sii.items():
                    samples[
                        (model_name, quantity, f"sii_{FAMILY_SHORT[left]}+{FAMILY_SHORT[right]}")
                    ][draw] = value
    rows: list[dict[str, object]] = []
    for model_name in stored:
        for quantity, _empty in quantities:
            point = point_values[(model_name, quantity)]
            phi_point = exact_shapley(point, FAMILY_ORDER)
            sii_point = exact_sii_pairwise(point, FAMILY_ORDER)
            for family in FAMILY_ORDER:
                key = f"phi_{FAMILY_SHORT[family]}"
                rows.append(
                    _interval_row(
                        cell,
                        model_name,
                        quantity,
                        "phi",
                        key,
                        float(phi_point[family]),
                        samples[(model_name, quantity, key)],
                    )
                )
            for (left, right), value in sii_point.items():
                key = f"sii_{FAMILY_SHORT[left]}+{FAMILY_SHORT[right]}"
                rows.append(
                    _interval_row(
                        cell,
                        model_name,
                        quantity,
                        "sii",
                        key,
                        float(value),
                        samples[(model_name, quantity, key)],
                    )
                )
    return rows


def _interval_row(
    cell: str,
    model: str,
    quantity_name: str,
    statistic: str,
    quantity_key: str,
    point: float,
    samples: np.ndarray,
) -> dict[str, object]:
    return {
        "cell": cell,
        "model": model,
        "quantity_name": quantity_name,
        "statistic": statistic,
        "quantity_key": quantity_key,
        "point": point,
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "n_bootstrap": int(samples.size),
    }


def _figure(sii: pd.DataFrame) -> plt.Figure:
    block = sii.loc[
        (sii["cell"] == "N1500_SNR20")
        & (sii["model"] == "random_forest")
        & (sii["quantity_name"] == "macro_f1")
    ].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    if block.empty:
        ax.set_title("No N=1500 RF Macro-F1 intervals")
        return fig
    y = np.arange(len(block))
    ax.hlines(y, block["ci_low"], block["ci_high"], color="#4c78a8")
    ax.plot(block["point"], y, "o", color="#1c1a16")
    ax.axvline(0.0, color="#888", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(block["quantity_key"])
    ax.set_xlabel("SII")
    ax.set_title("N=1500 RF Macro-F1, paired OOF 95% intervals")
    fig.tight_layout()
    return fig
