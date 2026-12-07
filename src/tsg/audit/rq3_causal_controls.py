"""Causal and finite-sample controls for the RQ3 surrogate audit.

The primary cell (N=1500, SNR=20 dB, R=20) is read and never rewritten.
Three supplementary controls are added beside it:

* Quasiperiodic-bin snaps each tone to the nearest DFT bin so the
  finite-window series has no spectral-leakage discontinuity.
* Endpoint matching crops a clean length-2N trajectory before noise is added.
* A right-tailed paired label permutation and a realization-grouped CV
  quantify finite-sample bias of the Original-versus-IAAFT AUROC.

The permutation null for random forests uses the published forest
(300 trees, ``balanced_subsample``, ``max_features='sqrt'``, seed 42).
Tree probabilities match ``RandomForestClassifier`` bit for bit; only the
per-tree scikit-learn validation dispatch is skipped, because that dispatch
dominates the cost and does not change the fitted trees.
"""

from __future__ import annotations

import html
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_random_state

from tsg.audit.artifacts import atomic_write_json, load_features_npz, save_table_csv
from tsg.audit.classification import ViewMetrics, _evaluate_view, _make_models
from tsg.audit.ensemble import realization_seed
from tsg.audit.features import all_feature_names, family_feature_mask, matrix_to_feature_row
from tsg.audit.health import diagnose_and_clean
from tsg.audit.stress_eval import multiclass_log_loss
from tsg.audit.surrogates import (
    FAMILY_VIEWS,
    SurrogateAuditConfig,
    _apply_observational_snr,
    _prepare_series_for_method,
    _surrogate_seed,
    summarize_dhvg_irreversibility,
)
from tsg.descriptors.base import DESCRIPTOR_IDS
from tsg.descriptors.config import DescriptorConfig
from tsg.generators.periodic import Quasiperiodic
from tsg.generators.registry import REGIME_LABELS
from tsg.generators.surrogates import make_surrogate

logger = logging.getLogger(__name__)

N_STEPS: int = 1500
SNR_DB: float = 20.0
MASTER_SEED: int = 42
PRIMARY_R: int = 20
STABILITY_R: int = 60
N_PERMUTATIONS: int = 500
N_FOLDS: int = 5
PERMUTATION_BASE_SEED: int = 42_000_017
GROUPED_SPLIT_SEED: int = 42
RF_TREES: int = 300
_INT32_MAX: int = int(np.iinfo(np.int32).max)

RQ3_REGIMES: tuple[str, ...] = (
    "white_noise",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic",
)
LINEAR_REGIMES: tuple[str, ...] = ("white_noise", "arma_correlated")
CHAOTIC_REGIMES: tuple[str, ...] = ("lorenz", "rossler", "henon", "logistic")
DISCRETE_MAPS: tuple[str, ...] = ("henon", "logistic")
VARIANT_BIN: str = "quasiperiodic_bin"
VARIANT_ENDPOINT: str = "quasiperiodic_endpoint"
PHYSIC_ID: str = "quasiperiodic"
KIND_ORIGINAL: str = "original"
KIND_IAAFT: str = "iaaft"
BINARY_KINDS: tuple[str, ...] = (KIND_ORIGINAL, KIND_IAAFT)
MODELS: tuple[str, ...] = ("random_forest", "logistic")
VIEWS: tuple[str, ...] = FAMILY_VIEWS

# Pilot on this 4-core host: one quasiperiodic IAAFT extraction, and one
# stock random-forest Original-versus-IAAFT cell (Visibility, correlated ARMA).
PILOT_JOB_SECONDS: float = 7.353
PILOT_STOCK_CELL_SECONDS: float = 2.25
PILOT_FAST_FIT_SECONDS: float = 0.216

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "reports"
    / "phase2_surrogates"
)
DEFAULT_OUTPUT = _REPO_ROOT / "outputs" / "reports" / "rq3_causal_controls"


@dataclass(frozen=True)
class QuasiperiodicDraw:
    """Amplitudes and phases shared by the canonical and leakage-free tones."""

    f1: float
    f2: float
    amplitude: float
    amp2: float
    phase1: float
    phase2: float
    phi: float


@dataclass(frozen=True)
class EndpointCrop:
    """Minimiser of the dimensionless endpoint mismatch on a length-2N series."""

    t0: int
    cost: float
    values: NDArray[np.floating]


@dataclass(frozen=True)
class RQ3ControlConfig:
    """Paths and sample sizes for the supplementary RQ3 controls."""

    bundle_dir: Path = DEFAULT_BUNDLE
    output_dir: Path = DEFAULT_OUTPUT
    n_steps: int = N_STEPS
    snr_db: float = SNR_DB
    seed: int = MASTER_SEED
    primary_r: int = PRIMARY_R
    stability_r: int = STABILITY_R
    n_permutations: int = N_PERMUTATIONS
    n_folds: int = N_FOLDS
    n_workers: int = 3
    overwrite_cache: bool = False

    @property
    def feature_dir(self) -> Path:
        return self.bundle_dir / "data"

    @property
    def published_tables(self) -> Path:
        return self.bundle_dir / "data" / "tables"


def paper_surrogate_config(*, n_realizations: int) -> SurrogateAuditConfig:
    """Surrogate configuration of the primary cell, with an explicit ``R``."""
    from dataclasses import replace

    cfg = SurrogateAuditConfig.from_yaml(
        _REPO_ROOT / "configs" / "phase2_surrogates.yaml"
    ).with_profile("paper")
    audit = replace(cfg.audit, n_steps=N_STEPS, n_realizations=int(n_realizations))
    return replace(cfg, audit=audit, snr_db=float(SNR_DB))


def round_half_up(value: float, ndigits: int = 3) -> str:
    """Round half away from zero and return a fixed-decimal string."""
    from decimal import Decimal, ROUND_HALF_UP

    quantum = Decimal("1").scaleb(-int(ndigits))
    decimal_value = Decimal(format(float(value), "f"))
    return format(decimal_value.quantize(quantum, rounding=ROUND_HALF_UP), "f")


# ---------------------------------------------------------------------------
# Quasiperiodic leakage controls
# ---------------------------------------------------------------------------


def draw_quasiperiodic(seed: int, n_steps: int) -> QuasiperiodicDraw:
    """Replay ``Quasiperiodic.generate`` and keep the realised parameters.

    Parameters
    ----------
    seed
        Realization seed ``s(quasiperiodic, r)`` from Eq. (S1).
    n_steps
        Length used only to build the companion series. The random draw
        itself does not depend on length.
    """
    series = Quasiperiodic().generate(int(n_steps), seed=int(seed))
    params = series.params
    return QuasiperiodicDraw(
        f1=float(params["f1"]),
        f2=float(params["f2"]),
        amplitude=float(params["amplitude"]),
        amp2=float(params["amp2"]),
        phase1=float(params["phase1"]),
        phase2=float(params["phase2"]),
        phi=float(params["phi"]),
    )


def synthesize_two_tone(
    draw: QuasiperiodicDraw,
    n_steps: int,
    f1: float,
    f2: float,
) -> NDArray[np.floating]:
    """Two-tone series with the draw's amplitudes and phases."""
    t = np.arange(int(n_steps), dtype=float)
    values = draw.amplitude * np.sin(2.0 * np.pi * f1 * t + draw.phase1)
    values = values + draw.amp2 * np.sin(2.0 * np.pi * f2 * t + draw.phase2)
    return np.asarray(values, dtype=float)


def snap_dft_frequencies(
    f1: float,
    f2: float,
    n_steps: int,
) -> tuple[int, int, float, float]:
    """Snap cycles-per-sample to the nearest DFT bins, keeping the bins distinct.

    Ties in ``round`` follow NumPy's half-to-even rule. If both tones land on
    the same bin, ``k2`` moves one bin toward its pre-round value.

    Returns
    -------
    tuple
        ``(k1, k2, f1', f2')`` with ``f' = k / N``.
    """
    n_steps = int(n_steps)
    raw1 = float(f1) * n_steps
    raw2 = float(f2) * n_steps
    k1 = int(np.rint(raw1))
    k2 = int(np.rint(raw2))
    if k1 == k2:
        if raw2 < k2:
            k2 -= 1
        elif raw2 > k2:
            k2 += 1
        else:
            k2 = k1 + 1 if k1 + 1 <= n_steps - 1 else k1 - 1
        if k2 == k1:
            k2 = k1 - 1 if k1 > 0 else k1 + 1
    return k1, k2, k1 / n_steps, k2 / n_steps


def periodic_extension_gap(
    draw: QuasiperiodicDraw,
    n_steps: int,
    f1: float,
    f2: float,
) -> float:
    """``x_N - x_0`` of the clean tone. Integer DFT bins make this gap zero."""
    n_steps = int(n_steps)
    x0 = draw.amplitude * np.sin(draw.phase1) + draw.amp2 * np.sin(draw.phase2)
    x_n = draw.amplitude * np.sin(2.0 * np.pi * f1 * n_steps + draw.phase1)
    x_n += draw.amp2 * np.sin(2.0 * np.pi * f2 * n_steps + draw.phase2)
    return float(x_n - x0)


def endpoint_cost(values: NDArray[np.floating], t0: int, n_steps: int) -> float:
    """Dimensionless level-and-slope mismatch ``J(t0)`` on a length-2N series.

    ``Var`` is the population variance of the whole clean series, and
    ``Δx_t = x_{t+1} - x_t``. ``t0`` runs over ``0, …, N-2`` so that both
    the level at ``t0+N`` and the slope at ``t0+N`` exist.
    """
    x = np.asarray(values, dtype=float).ravel()
    n_steps = int(n_steps)
    if x.size != 2 * n_steps:
        raise ValueError(f"Expected length {2 * n_steps}, got {x.size}")
    if not 0 <= int(t0) <= n_steps - 2:
        raise ValueError(f"t0={t0} is outside 0..{n_steps - 2}")
    dx = np.diff(x)
    var_x = float(np.var(x))
    var_dx = float(np.var(dx))
    if var_x <= 0.0:
        var_x = 1.0
    if var_dx <= 0.0:
        var_dx = 1.0
    level = (x[t0 + n_steps] - x[t0]) ** 2 / var_x
    slope = (dx[t0 + n_steps] - dx[t0]) ** 2 / var_dx
    return float(level + slope)


def crop_endpoint_match(values: NDArray[np.floating], n_steps: int) -> EndpointCrop:
    """Crop ``N`` samples starting at the ``t0`` that minimizes ``J(t0)``.

    Ties keep the smallest ``t0``. The crop is ``x[t0:t0+N]`` and is still clean:
    observational noise is applied only after the crop.
    """
    x = np.asarray(values, dtype=float).ravel()
    n_steps = int(n_steps)
    costs = [endpoint_cost(x, t0, n_steps) for t0 in range(n_steps - 1)]
    t0 = int(np.argmin(costs))
    segment = np.asarray(x[t0 : t0 + n_steps], dtype=float).copy()
    return EndpointCrop(t0=t0, cost=float(costs[t0]), values=segment)


def apply_observed_snr(
    values: NDArray[np.floating],
    *,
    realization: int,
    base_seed: int = MASTER_SEED,
    n_steps: int = N_STEPS,
    snr_db: float = SNR_DB,
) -> NDArray[np.floating]:
    """Add Eq. (S2) noise with the quasiperiodic stream, scaled to this series.

    The Gaussian draw is ``difficulty_noise_seed`` of regime ``quasiperiodic``.
    The scale uses ``Var`` of ``values``, so the observed series sits at
    ``snr_db`` exactly. A longer or shorter clean tone therefore shares the
    standard-normal stream and not the noise amplitude.
    """
    return _apply_observational_snr(
        np.asarray(values, dtype=float).ravel(),
        snr_db=float(snr_db),
        base_seed=int(base_seed),
        dataset_id=PHYSIC_ID,
        realization=int(realization),
        n_steps=int(n_steps),
    )


def clean_variant_series(
    variant: str,
    realization: int,
    *,
    n_steps: int = N_STEPS,
    base_seed: int = MASTER_SEED,
) -> tuple[NDArray[np.floating], dict[str, float]]:
    """Clean (noiseless) canonical, DFT-binned, or endpoint-matched series."""
    seed = realization_seed(int(base_seed), PHYSIC_ID, int(realization))
    if variant == PHYSIC_ID:
        draw = draw_quasiperiodic(seed, n_steps)
        values = synthesize_two_tone(draw, n_steps, draw.f1, draw.f2)
        meta = {
            "f1": draw.f1,
            "f2": draw.f2,
            "gap": periodic_extension_gap(draw, n_steps, draw.f1, draw.f2),
            "t0": -1.0,
            "endpoint_j": float("nan"),
            "k1": -1.0,
            "k2": -1.0,
        }
        return values, meta
    if variant == VARIANT_BIN:
        draw = draw_quasiperiodic(seed, n_steps)
        k1, k2, f1p, f2p = snap_dft_frequencies(draw.f1, draw.f2, n_steps)
        values = synthesize_two_tone(draw, n_steps, f1p, f2p)
        meta = {
            "f1": f1p,
            "f2": f2p,
            "gap": periodic_extension_gap(draw, n_steps, f1p, f2p),
            "t0": -1.0,
            "endpoint_j": float("nan"),
            "k1": float(k1),
            "k2": float(k2),
        }
        return values, meta
    if variant == VARIANT_ENDPOINT:
        draw = draw_quasiperiodic(seed, 2 * n_steps)
        long_values = synthesize_two_tone(draw, 2 * n_steps, draw.f1, draw.f2)
        crop = crop_endpoint_match(long_values, n_steps)
        # Gap of the cropped window, not of the uncropped tone at t=0.
        junction = float(long_values[crop.t0 + n_steps] - long_values[crop.t0])
        meta = {
            "f1": draw.f1,
            "f2": draw.f2,
            "gap": junction,
            "t0": float(crop.t0),
            "endpoint_j": float(crop.cost),
            "k1": -1.0,
            "k2": -1.0,
        }
        return crop.values, meta
    raise KeyError(f"Unknown quasiperiodic variant {variant!r}")


# ---------------------------------------------------------------------------
# Scores: headroom, log-loss, additive split
# ---------------------------------------------------------------------------


def additive_decomposition(
    score_original: float,
    score_shuffled: float,
    score_ft: float,
    score_iaaft: float,
) -> dict[str, float]:
    """Telescoping split of Eqs. (6)–(7) for any higher-is-better score."""
    return {
        "score_original": float(score_original),
        "score_shuffled": float(score_shuffled),
        "score_ft": float(score_ft),
        "score_iaaft": float(score_iaaft),
        "delta_T": float(score_original - score_shuffled),
        "delta_lin": float(score_ft - score_shuffled),
        "delta_iaaft_ft": float(score_iaaft - score_ft),
        "delta_nl": float(score_original - score_iaaft),
    }


def headroom_fraction(delta_nl: float, score_iaaft: float) -> float:
    """Fraction of the remaining margin closed by ``delta_nl``.

    The denominator is ``1 - score_iaaft``. A negative ``delta_nl`` (Similarity
    under random forests) produces a negative fraction and is a valid result.
    """
    margin = 1.0 - float(score_iaaft)
    if not np.isfinite(margin) or margin == 0.0:
        return float("nan")
    return float(delta_nl) / margin


def foldwise_neg_logloss(view: ViewMetrics) -> tuple[float, float]:
    """Mean and sample std of per-fold ``-log_loss``.

    This is the Table S5 definition. :func:`multiclass_log_loss` clips
    probabilities to ``[1e-15, 1]``, renormalises each row, and calls
    :func:`sklearn.metrics.log_loss`, which uses the natural logarithm.
    """
    if view.y_proba is None or view.fold_id is None:
        return float("nan"), 0.0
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


def decomposition_is_consistent(parts: dict[str, float], *, atol: float = 1e-8) -> bool:
    """Return True when the four additive pieces rebuild the original score."""
    total = (
        parts["score_shuffled"]
        + parts["delta_lin"]
        + parts["delta_iaaft_ft"]
        + parts["delta_nl"]
    )
    return bool(np.isfinite(total) and abs(total - parts["score_original"]) <= atol)


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def pair_grouped_splits(
    realization: NDArray[np.integer] | Sequence[int],
    *,
    n_splits: int = N_FOLDS,
    seed: int = GROUPED_SPLIT_SEED,
) -> list[tuple[NDArray[np.integer], NDArray[np.integer]]]:
    """5-fold splits that keep ``orig_r`` and ``iaaft_r`` in the same fold.

    Realization ids are shuffled with ``np.random.default_rng(seed)`` and cut
    into contiguous blocks. Each realization contributes one original and one
    IAAFT row, so every fold stays balanced 50/50. This splitter is not
    ``StratifiedKFold``; the Table 6 statistic keeps using that splitter.
    """
    realization = np.asarray(realization, dtype=int)
    unique = np.unique(realization)
    if unique.size < n_splits:
        raise ValueError(f"Need at least {n_splits} realizations, got {unique.size}")
    order = unique.copy()
    rng = np.random.default_rng(int(seed))
    rng.shuffle(order)
    blocks = np.array_split(order, int(n_splits))
    splits: list[tuple[NDArray[np.integer], NDArray[np.integer]]] = []
    index = np.arange(realization.size)
    for hold in blocks:
        hold_set = set(int(v) for v in hold.tolist())
        test = index[np.isin(realization, list(hold_set))]
        train = index[~np.isin(realization, list(hold_set))]
        splits.append((train.astype(int), test.astype(int)))
    return splits


def stratified_splits(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    *,
    n_splits: int = N_FOLDS,
    seed: int = MASTER_SEED,
) -> Iterator[tuple[NDArray[np.integer], NDArray[np.integer]]]:
    """Yield ``StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, y)``."""
    splitter = StratifiedKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(seed),
    )
    yield from splitter.split(x, y)


def _view_column_mask(columns: Sequence[str], view: str) -> np.ndarray:
    if view == "full":
        return np.ones(len(columns), dtype=bool)
    return family_feature_mask(columns, view)


def prepare_binary_matrix(
    frame: pd.DataFrame,
    columns: Sequence[str],
    view: str,
    config: SurrogateAuditConfig,
) -> tuple[NDArray[np.floating], NDArray[np.integer], NDArray[np.integer]] | None:
    """Clean one family view. Rows stay in ``(realization, original-then-iaaft)`` order."""
    kind_rank = frame["surrogate_kind"].map({KIND_ORIGINAL: 0, KIND_IAAFT: 1})
    ordered = frame.assign(_kind_rank=kind_rank).sort_values(
        ["realization", "_kind_rank"]
    ).drop(columns="_kind_rank")
    mask = _view_column_mask(columns, view)
    view_frame = pd.DataFrame(
        ordered.loc[:, list(columns)].to_numpy(dtype=float)[:, mask],
        columns=[name for name, keep in zip(columns, mask) if keep],
    )
    if view_frame.shape[1] == 0:
        return None
    health = diagnose_and_clean(view_frame, config.audit)
    if health.x_clean.shape[1] == 0:
        return None
    x = health.x_clean.to_numpy(dtype=float)
    y = (ordered["surrogate_kind"].to_numpy() == KIND_ORIGINAL).astype(int)
    realization = ordered["realization"].to_numpy(dtype=int)
    return x, y, realization


def _mean_auroc(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    splits: Sequence[tuple[NDArray[np.integer], NDArray[np.integer]]] | Iterator,
    positive_scores,
) -> float:
    aucs: list[float] = []
    for train_idx, test_idx in splits:
        y_test = y[test_idx]
        if np.unique(y_test).size < 2:
            continue
        scores = positive_scores(train_idx, test_idx)
        aucs.append(float(roc_auc_score(y_test, scores)))
    if not aucs:
        return float("nan")
    return float(np.mean(aucs))


def _stock_positive_scores(
    model: Pipeline,
    x: NDArray[np.floating],
    y: NDArray[np.integer],
):
    def _scores(train_idx: NDArray[np.integer], test_idx: NDArray[np.integer]) -> NDArray[np.floating]:
        fitted = clone(model)
        fitted.fit(x[train_idx], y[train_idx])
        return np.asarray(fitted.predict_proba(x[test_idx])[:, 1], dtype=float)

    return _scores


def fast_forest_positive_scores(
    x_train: NDArray[np.floating],
    y_train: NDArray[np.integer],
    x_test: NDArray[np.floating],
    *,
    n_estimators: int = RF_TREES,
    seed: int = MASTER_SEED,
) -> NDArray[np.floating]:
    """Positive-class probabilities of the published random forest.

    Bootstrap draws, balanced-subsample weights, and ``sqrt`` feature picks
    follow ``RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
    random_state=seed)``. The returned probabilities match that estimator.
    """
    scaler = StandardScaler()
    x_train_s = np.ascontiguousarray(scaler.fit_transform(x_train), dtype=np.float32)
    x_test_s = np.ascontiguousarray(scaler.transform(x_test), dtype=np.float32)
    y = np.ascontiguousarray(y_train, dtype=np.int32)
    n_samples = int(x_train_s.shape[0])
    rng = check_random_state(int(seed))
    seeds = [int(rng.randint(_INT32_MAX)) for _ in range(int(n_estimators))]
    acc = np.zeros(x_test_s.shape[0], dtype=np.float64)
    for tree_seed in seeds:
        tree_rng = check_random_state(tree_seed)
        indices = tree_rng.randint(0, n_samples, n_samples).astype(np.int32)
        weights = _balanced_subsample_weights(y, indices, n_samples)
        tree = DecisionTreeClassifier(max_features="sqrt", random_state=tree_seed)
        tree._fit(
            x_train_s,
            y,
            sample_weight=weights,
            check_input=False,
            missing_values_in_feature_mask=None,
        )
        proba = tree.predict_proba(x_test_s, check_input=False)
        classes = [int(c) for c in tree.classes_]
        if 1 in classes:
            acc += proba[:, classes.index(1)]
    return acc / float(len(seeds))


def _balanced_subsample_weights(
    y: NDArray[np.integer],
    indices: NDArray[np.integer],
    n_samples: int,
) -> NDArray[np.floating]:
    """Bootstrap counts times the balanced weight of the bootstrap subsample."""
    counts = np.bincount(indices, minlength=int(n_samples)).astype(np.float64)
    y_sub = y[indices]
    classes, inverse = np.unique(y_sub, return_inverse=True)
    freq = np.bincount(inverse).astype(np.float64)
    recip = y_sub.size / (float(classes.size) * freq)
    weight = np.zeros(int(n_samples), dtype=np.float64)
    for label, scale in zip(classes, recip):
        weight[y == label] = float(scale)
    return counts * weight


def stock_binary_auroc(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    model: Pipeline,
    *,
    n_splits: int = N_FOLDS,
    seed: int = MASTER_SEED,
) -> float:
    """Table 6 statistic: mean fold AUROC under stratified CV."""
    return _mean_auroc(
        x,
        y,
        stratified_splits(x, y, n_splits=n_splits, seed=seed),
        _stock_positive_scores(model, x, y),
    )


def grouped_binary_auroc(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    realization: NDArray[np.integer],
    model: Pipeline,
    *,
    n_splits: int = N_FOLDS,
    seed: int = GROUPED_SPLIT_SEED,
) -> float:
    """Same models as Table 6, with the realization-grouped splitter."""
    return _mean_auroc(
        x,
        y,
        pair_grouped_splits(realization, n_splits=n_splits, seed=seed),
        _stock_positive_scores(model, x, y),
    )


def fast_forest_auroc(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    *,
    n_splits: int = N_FOLDS,
    seed: int = MASTER_SEED,
    n_estimators: int = RF_TREES,
) -> float:
    """Stratified AUROC of :func:`fast_forest_positive_scores`."""

    def _scores(train_idx, test_idx):
        return fast_forest_positive_scores(
            x[train_idx],
            y[train_idx],
            x[test_idx],
            n_estimators=n_estimators,
            seed=seed,
        )

    return _mean_auroc(
        x,
        y,
        stratified_splits(x, y, n_splits=n_splits, seed=seed),
        _scores,
    )


# ---------------------------------------------------------------------------
# Paired label permutation
# ---------------------------------------------------------------------------


def apply_pair_swaps(
    y: NDArray[np.integer],
    realization: NDArray[np.integer],
    swap: NDArray[np.bool_],
) -> NDArray[np.integer]:
    """Flip Original/IAAFT labels inside the realizations marked by ``swap``.

    ``swap[i]`` refers to ``unique(realization)[i]`` in ascending order.
    Swapping both members of a pair preserves the 50/50 margin.
    """
    out = np.asarray(y, dtype=int).copy()
    order = np.unique(realization)
    if swap.shape != order.shape:
        raise ValueError(f"swap length {swap.size} != {order.size} realizations")
    for flag, ident in zip(swap.tolist(), order.tolist()):
        if not flag:
            continue
        rows = np.flatnonzero(realization == ident)
        out[rows] = 1 - out[rows]
    return out


def paired_swap_masks(
    n_realizations: int,
    n_permutations: int,
    seed: int,
) -> NDArray[np.bool_]:
    """``(B, R)`` Bernoulli(1/2) masks from ``np.random.default_rng(seed)``."""
    rng = np.random.default_rng(int(seed))
    return rng.random((int(n_permutations), int(n_realizations))) < 0.5


def permutation_seed(regime_index: int, view_index: int, model_index: int) -> int:
    """Independent permutation stream for one cell. It does not reuse seed 42."""
    return int(
        PERMUTATION_BASE_SEED
        + 1_000 * int(regime_index)
        + 10 * int(view_index)
        + int(model_index)
    )


def right_tailed_pvalue(t_obs: float, t_null: NDArray[np.floating]) -> float:
    """``(1 + #{T_b >= T_obs}) / (B + 1)``."""
    null = np.asarray(t_null, dtype=float)
    n_ge = int(np.sum(null >= float(t_obs)))
    return float(n_ge + 1) / float(null.size + 1)


def two_sided_pvalue(t_obs: float, t_null: NDArray[np.floating]) -> float:
    """Add-one two-sided p-value about the permutation mean. Metadata only."""
    null = np.asarray(t_null, dtype=float)
    center = float(np.mean(null))
    distance = np.abs(null - center)
    observed = abs(float(t_obs) - center)
    n_ge = int(np.sum(distance >= observed))
    return float(n_ge + 1) / float(null.size + 1)


def _permutation_statistic(
    x: NDArray[np.floating],
    y_perm: NDArray[np.integer],
    *,
    model_name: str,
    model: Pipeline | None,
    n_splits: int,
    seed: int,
) -> float:
    """One permutation: ``StratifiedKFold(...).split(x, y_perm)`` then refit."""
    splits = stratified_splits(x, y_perm, n_splits=n_splits, seed=seed)
    if model_name == "random_forest":

        def _scores(train_idx, test_idx):
            return fast_forest_positive_scores(
                x[train_idx],
                y_perm[train_idx],
                x[test_idx],
                seed=seed,
            )

        return _mean_auroc(x, y_perm, splits, _scores)
    if model is None:
        raise ValueError("Logistic permutation requires the published pipeline")
    return _mean_auroc(
        x,
        y_perm,
        splits,
        _stock_positive_scores(model, x, y_perm),
    )


def permute_binary_auroc(
    x: NDArray[np.floating],
    y: NDArray[np.integer],
    realization: NDArray[np.integer],
    *,
    model_name: str,
    model: Pipeline | None,
    n_permutations: int,
    perm_seed: int,
    n_splits: int = N_FOLDS,
    cv_seed: int = MASTER_SEED,
) -> dict[str, Any]:
    """Right-tailed paired permutation of the stratified Original-versus-IAAFT AUROC."""
    if model_name == "random_forest":
        t_obs = fast_forest_auroc(x, y, n_splits=n_splits, seed=cv_seed)
    else:
        if model is None:
            raise ValueError("Logistic permutation requires the published pipeline")
        t_obs = stock_binary_auroc(x, y, model, n_splits=n_splits, seed=cv_seed)
    n_realizations = int(np.unique(realization).size)
    masks = paired_swap_masks(n_realizations, n_permutations, perm_seed)
    null_values = np.empty(int(n_permutations), dtype=float)
    for b, swap in enumerate(masks):
        y_perm = apply_pair_swaps(y, realization, swap)
        null_values[b] = _permutation_statistic(
            x,
            y_perm,
            model_name=model_name,
            model=model,
            n_splits=n_splits,
            seed=cv_seed,
        )
    return {
        "t_obs": float(t_obs),
        "null_mean": float(np.mean(null_values)),
        "p_right": right_tailed_pvalue(t_obs, null_values),
        "p_two_sided": two_sided_pvalue(t_obs, null_values),
        "n_ge": int(np.sum(null_values >= t_obs)),
        "n_permutations": int(n_permutations),
        "t_null": null_values,
    }


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------


def _bundle_frame(config: RQ3ControlConfig) -> tuple[pd.DataFrame, list[str]]:
    raw = load_features_npz(config.feature_dir / "features_raw.npz")
    columns = [str(name) for name in raw["feature_names"]]
    frame = pd.DataFrame(np.asarray(raw["X"], dtype=float), columns=columns)
    frame["dataset_id"] = [str(v) for v in raw["y"]]
    frame["surrogate_kind"] = [str(v) for v in raw["transform_or_kind"]]
    frame["realization"] = np.asarray(raw["realization_ids"], dtype=int)
    return frame, columns


def _binary_subset(frame: pd.DataFrame, regime: str, n_realizations: int) -> pd.DataFrame:
    mask = (
        (frame["dataset_id"] == regime)
        & frame["surrogate_kind"].isin(BINARY_KINDS)
        & (frame["realization"] < int(n_realizations))
    )
    return frame.loc[mask].copy()


def _cache_path(config: RQ3ControlConfig, dataset_id: str, realization: int, kind: str) -> Path:
    return (
        config.output_dir
        / "cache"
        / f"{dataset_id}__r{int(realization):04d}__{kind}.npz"
    )


def _read_job_cache(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {
            "dataset_id": str(data["dataset_id"]),
            "realization": int(data["realization"]),
            "surrogate_kind": str(data["surrogate_kind"]),
            "features": np.asarray(data["features"], dtype=float),
            "kl_inout": float(data["kl_inout"]),
            "i_dir": float(data["i_dir"]),
        }


def _write_job_cache(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dataset_id=np.asarray(record["dataset_id"]),
        realization=np.asarray(record["realization"]),
        surrogate_kind=np.asarray(record["surrogate_kind"]),
        features=np.asarray(record["features"], dtype=float),
        kl_inout=np.asarray(record["kl_inout"]),
        i_dir=np.asarray(record["i_dir"]),
    )


def _record_from_matrix(
    matrix: pd.DataFrame,
    *,
    dataset_id: str,
    realization: int,
    kind: str,
    methods: Sequence[str],
) -> dict[str, Any]:
    row = matrix_to_feature_row(matrix, methods=methods)
    names = all_feature_names(methods, DESCRIPTOR_IDS)
    kl = float(matrix.loc["kl_inout", "dHVG"]) if "kl_inout" in matrix.index else float("nan")
    i_dir = float(matrix.loc["i_dir", "dHVG"]) if "i_dir" in matrix.index else float("nan")
    return {
        "dataset_id": dataset_id,
        "realization": int(realization),
        "surrogate_kind": kind,
        "features": np.asarray([row[name] for name in names], dtype=float),
        "kl_inout": kl,
        "i_dir": i_dir,
    }


def _kl_is_cached(path: Path) -> bool:
    with np.load(path, allow_pickle=False) as data:
        return bool(np.isfinite(float(data["kl_inout"])))


def _usable_cache(path: Path, overwrite: bool) -> dict[str, Any] | None:
    """Return a cached job only when ``kl_inout`` was actually stored."""
    if overwrite or not path.exists():
        return None
    record = _read_job_cache(path)
    if not np.isfinite(record["kl_inout"]):
        return None
    return record


def _method_transformers(methods: Sequence[str]) -> dict[str, Any]:
    from tsg.graphs.config import TS2GSuiteConfig
    from tsg.graphs.registry import build_transformers

    return {
        item.method: item
        for item in build_transformers(TS2GSuiteConfig(methods=list(methods)))
        if item.method in methods
    }


def _record_with_dhvg_kl(
    values: NDArray[np.floating],
    *,
    stored_id: str,
    physic_id: str,
    realization: int,
    kind: str,
    audit: Any,
    transformers: dict[str, Any],
    pipeline: Any,
) -> dict[str, Any]:
    """One descriptor pass. ``kl_inout`` lives in extractor extras, not the 16-vector."""
    from tsg.descriptors.pipeline import results_to_matrix

    desc_results = []
    kl = float("nan")
    for method in audit.methods:
        transformed = _prepare_series_for_method(values, physic_id, method, audit)
        graph_result = transformers[method].transform(
            transformed,
            physic_id,
            regime=REGIME_LABELS[physic_id],
        )
        result = pipeline.compute(
            graph_result.graph,
            dataset_id=physic_id,
            method=method,
            regime=REGIME_LABELS[physic_id],
            family=graph_result.family,
        )
        desc_results.append(result)
        if method == "dHVG":
            kl = float(result.extras.get("kl_inout", float("nan")))
    if not np.isfinite(kl):
        raise RuntimeError(f"dHVG kl_inout missing for {stored_id} r={realization} {kind}")
    matrix = results_to_matrix(desc_results, method_order=list(audit.methods))
    record = _record_from_matrix(
        matrix,
        dataset_id=stored_id,
        realization=realization,
        kind=kind,
        methods=audit.methods,
    )
    record["kl_inout"] = kl
    return record


def _canonical_surrogate_values(
    dataset_id: str,
    realization: int,
    kind: str,
    *,
    surrogate_config: SurrogateAuditConfig,
    generator_config: Any,
) -> NDArray[np.floating]:
    """Same series as ``_surrogate_job``, kept so the dHVG graph is not discarded."""
    from dataclasses import replace

    from tsg.generators.registry import build_generator

    audit = surrogate_config.audit
    configured = replace(
        generator_config,
        global_params=replace(
            generator_config.global_params,
            n_steps=audit.n_steps,
            seed=audit.seed,
            n_samples=1,
        ),
    )
    generator = build_generator(dataset_id, configured)
    seed = realization_seed(audit.seed, dataset_id, realization)
    series = generator.generate(audit.n_steps, seed=seed)
    values = _apply_observational_snr(
        np.asarray(series.values, dtype=float).ravel(),
        snr_db=surrogate_config.snr_db,
        base_seed=audit.seed,
        dataset_id=dataset_id,
        realization=realization,
        n_steps=audit.n_steps,
    )
    rng = np.random.default_rng(_surrogate_seed(seed, kind, realization))
    return np.asarray(
        make_surrogate(
            values,
            kind,
            rng,
            max_iter=surrogate_config.iaaft_max_iter,
            min_iter=surrogate_config.iaaft_min_iter,
            tol=surrogate_config.iaaft_tol,
        ),
        dtype=float,
    )


def _extract_variant_job(
    variant: str,
    realization: int,
    kind: str,
    *,
    config: RQ3ControlConfig,
    surrogate_config: SurrogateAuditConfig,
    generator_config: Any,
    descriptor_config: DescriptorConfig,
) -> dict[str, Any]:
    """One (variant, realization, original|iaaft) extraction. Cache is per job."""
    del generator_config  # Variants do not use the canonical generator registry.
    path = _cache_path(config, variant, realization, kind)
    cached = _usable_cache(path, config.overwrite_cache)
    if cached is not None:
        return cached
    audit = surrogate_config.audit
    clean, _meta = clean_variant_series(
        variant,
        realization,
        n_steps=config.n_steps,
        base_seed=config.seed,
    )
    noisy = apply_observed_snr(
        clean,
        realization=realization,
        base_seed=config.seed,
        n_steps=config.n_steps,
        snr_db=config.snr_db,
    )
    seed = realization_seed(config.seed, PHYSIC_ID, realization)
    rng = np.random.default_rng(_surrogate_seed(seed, kind, realization))
    surrogate = make_surrogate(
        noisy,
        kind,
        rng,
        max_iter=surrogate_config.iaaft_max_iter,
        min_iter=surrogate_config.iaaft_min_iter,
        tol=surrogate_config.iaaft_tol,
    )
    from tsg.descriptors.pipeline import DescriptorPipeline

    record = _record_with_dhvg_kl(
        np.asarray(surrogate, dtype=float),
        stored_id=variant,
        physic_id=PHYSIC_ID,
        realization=realization,
        kind=kind,
        audit=audit,
        transformers=_method_transformers(audit.methods),
        pipeline=DescriptorPipeline(config=descriptor_config),
    )
    _write_job_cache(path, record)
    return record


def _extract_canonical_job(
    dataset_id: str,
    realization: int,
    kind: str,
    *,
    config: RQ3ControlConfig,
    surrogate_config: SurrogateAuditConfig,
    generator_config: Any,
    descriptor_config: DescriptorConfig,
) -> dict[str, Any]:
    path = _cache_path(config, dataset_id, realization, kind)
    cached = _usable_cache(path, config.overwrite_cache)
    if cached is not None:
        return cached
    from tsg.descriptors.pipeline import DescriptorPipeline

    audit = surrogate_config.audit
    values = _canonical_surrogate_values(
        dataset_id,
        realization,
        kind,
        surrogate_config=surrogate_config,
        generator_config=generator_config,
    )
    record = _record_with_dhvg_kl(
        values,
        stored_id=dataset_id,
        physic_id=dataset_id,
        realization=realization,
        kind=kind,
        audit=audit,
        transformers=_method_transformers(audit.methods),
        pipeline=DescriptorPipeline(config=descriptor_config),
    )
    _write_job_cache(path, record)
    return record


def _job_entry(spec: tuple[str, int, str]) -> tuple[str, int, str]:
    return spec


def _dispatch_extract(
    kind_tag: str,
    dataset_id: str,
    realization: int,
    kind: str,
    config: RQ3ControlConfig,
    surrogate_config: SurrogateAuditConfig,
    generator_config: Any,
    descriptor_config: DescriptorConfig,
) -> dict[str, Any]:
    """Picklable wrapper so joblib does not have to serialize a closure."""
    if kind_tag == "canonical":
        return _extract_canonical_job(
            dataset_id,
            realization,
            kind,
            config=config,
            surrogate_config=surrogate_config,
            generator_config=generator_config,
            descriptor_config=descriptor_config,
        )
    return _extract_variant_job(
        dataset_id,
        realization,
        kind,
        config=config,
        surrogate_config=surrogate_config,
        generator_config=generator_config,
        descriptor_config=descriptor_config,
    )


def extract_missing_records(config: RQ3ControlConfig) -> pd.DataFrame:
    """Extract original and IAAFT features that the primary bundle does not hold.

    Canonical regimes are reused for ``r < primary_r``. New work is
    ``r = primary_r .. stability_r-1`` for the seven regimes, every
    ``quasiperiodic_bin`` realization through ``stability_r``, and the
    endpoint-matched arm at ``primary_r`` only.
    """
    from tsg.audit.ensemble import load_generator_suite_config
    from joblib import Parallel, delayed

    surrogate_config = paper_surrogate_config(n_realizations=config.stability_r)
    generator_config = load_generator_suite_config()
    descriptor_config = DescriptorConfig()
    jobs: list[tuple[str, int, str, str]] = []
    for realization in range(config.primary_r, config.stability_r):
        for dataset_id in RQ3_REGIMES:
            for kind in BINARY_KINDS:
                jobs.append(("canonical", dataset_id, realization, kind))
    for realization in range(config.stability_r):
        for kind in BINARY_KINDS:
            jobs.append(("variant", VARIANT_BIN, realization, kind))
    for realization in range(config.primary_r):
        for kind in BINARY_KINDS:
            jobs.append(("variant", VARIANT_ENDPOINT, realization, kind))
    logger.info("Extracting %d Original/IAAFT records with %d workers", len(jobs), config.n_workers)
    if config.n_workers > 1:
        records = Parallel(n_jobs=config.n_workers)(
            delayed(_dispatch_extract)(
                *job,
                config,
                surrogate_config,
                generator_config,
                descriptor_config,
            )
            for job in jobs
        )
    else:
        records = [
            _dispatch_extract(
                *job,
                config,
                surrogate_config,
                generator_config,
                descriptor_config,
            )
            for job in jobs
        ]
    return _records_to_frame(records)


def _records_to_frame(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    names = all_feature_names(
        paper_surrogate_config(n_realizations=PRIMARY_R).audit.methods,
        DESCRIPTOR_IDS,
    )
    rows = []
    for record in records:
        row = {name: float(value) for name, value in zip(names, record["features"])}
        row["dataset_id"] = record["dataset_id"]
        row["surrogate_kind"] = record["surrogate_kind"]
        row["realization"] = int(record["realization"])
        row["kl_inout"] = float(record["kl_inout"])
        row["i_dir"] = float(record["i_dir"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_or_extract(config: RQ3ControlConfig) -> pd.DataFrame:
    """Return newly extracted rows, using the on-disk cache when it is complete."""
    expected = (
        len(RQ3_REGIMES) * (config.stability_r - config.primary_r) * 2
        + config.stability_r * 2
        + config.primary_r * 2
    )
    cache_dir = config.output_dir / "cache"
    cached = list(cache_dir.glob("*.npz")) if cache_dir.exists() else []
    kl_ready = False
    if len(cached) >= expected and not config.overwrite_cache:
        kl_ready = all(_kl_is_cached(path) for path in cached)
    if kl_ready:
        logger.info("Reusing %d cached control records", len(cached))
        return _records_to_frame([_read_job_cache(path) for path in sorted(cached)])
    frame = extract_missing_records(config)
    out = config.output_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    feature_cols = [c for c in frame.columns if c not in {"dataset_id", "surrogate_kind", "realization", "kl_inout", "i_dir"}]
    np.savez_compressed(
        out / "features_controls.npz",
        X=frame.loc[:, feature_cols].to_numpy(dtype=float),
        feature_names=np.asarray(feature_cols, dtype=object),
        dataset_id=frame["dataset_id"].to_numpy(dtype=object),
        surrogate_kind=frame["surrogate_kind"].to_numpy(dtype=object),
        realization=frame["realization"].to_numpy(dtype=int),
        kl_inout=frame["kl_inout"].to_numpy(dtype=float),
        i_dir=frame["i_dir"].to_numpy(dtype=float),
    )
    return frame


def assemble_binary_frame(
    bundle: pd.DataFrame,
    extracted: pd.DataFrame,
    regime: str,
    n_realizations: int,
) -> pd.DataFrame:
    """Binary rows for ``regime`` at a given ``R``, preferring the primary bundle."""
    if regime in RQ3_REGIMES and n_realizations <= PRIMARY_R:
        return _binary_subset(bundle, regime, n_realizations)
    parts: list[pd.DataFrame] = []
    if regime in RQ3_REGIMES:
        parts.append(_binary_subset(bundle, regime, min(n_realizations, PRIMARY_R)))
        extra = extracted[
            (extracted["dataset_id"] == regime)
            & extracted["surrogate_kind"].isin(BINARY_KINDS)
            & (extracted["realization"] >= PRIMARY_R)
            & (extracted["realization"] < n_realizations)
        ]
        parts.append(extra)
    else:
        extra = extracted[
            (extracted["dataset_id"] == regime)
            & extracted["surrogate_kind"].isin(BINARY_KINDS)
            & (extracted["realization"] < n_realizations)
        ]
        parts.append(extra)
    frame = pd.concat(parts, ignore_index=True)
    feature_cols = [
        c for c in bundle.columns if c not in {"dataset_id", "surrogate_kind", "realization"}
    ]
    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise KeyError(f"Extracted features are missing {missing[:5]}")
    meta = frame.loc[:, ["dataset_id", "surrogate_kind", "realization"]].copy()
    aligned = frame.loc[:, feature_cols].copy()
    return pd.concat([aligned, meta], axis=1)


# ---------------------------------------------------------------------------
# Evaluation drivers
# ---------------------------------------------------------------------------


def score_binary_panel(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    regime: str,
    n_realizations: int,
    config: SurrogateAuditConfig,
    models: dict[str, Pipeline],
) -> list[dict[str, Any]]:
    """Stratified and pair-grouped AUROC for every view and both classifiers."""
    rows: list[dict[str, Any]] = []
    for view in VIEWS:
        prepared = prepare_binary_matrix(frame, columns, view, config)
        if prepared is None:
            continue
        x, y, realization = prepared
        for model_name, model in models.items():
            stratified = stock_binary_auroc(x, y, model)
            grouped = grouped_binary_auroc(x, y, realization, model)
            for splitter, value in (("stratified", stratified), ("pair_grouped", grouped)):
                rows.append(
                    {
                        "regime": regime,
                        "family": view,
                        "model": model_name,
                        "n_realizations": int(n_realizations),
                        "splitter": splitter,
                        "auroc": float(value),
                    }
                )
    return rows


def multiclass_logloss_decomposition(
    bundle: pd.DataFrame,
    columns: Sequence[str],
    config: SurrogateAuditConfig,
) -> pd.DataFrame:
    """Off-ceiling additive decomposition on ``v = -LogLoss_OOF``.

    The CV, label order, and probability clipping match the primary multiclass
    path and Table S5. Random forests run single-threaded so the refit is
    deterministic. Macro-F1 headroom is taken from the published table, not
    from this refit.
    """
    audit = config.audit
    models = _make_models(audit.seed, rf_n_jobs=1)
    scores: dict[tuple[str, str, str], float] = {}
    for kind in ("original", "shuffled", "ft", "iaaft"):
        subset = bundle[bundle["surrogate_kind"] == kind]
        view_frame = pd.DataFrame(subset.loc[:, list(columns)].to_numpy(dtype=float), columns=list(columns))
        y = pd.Series(subset["dataset_id"].to_numpy(), name="dataset_id")
        health = diagnose_and_clean(view_frame, audit)
        from dataclasses import replace as _replace

        eval_config = _replace(audit, regimes=tuple(RQ3_REGIMES))
        for view in VIEWS:
            mask = _view_column_mask(list(health.x_clean.columns), view)
            x_view = health.x_clean.loc[:, mask]
            for model_name, model in models.items():
                metrics = _evaluate_view(
                    x_view,
                    y,
                    view=view,
                    model_name=model_name,
                    model=clone(model),
                    config=eval_config,
                )
                neg_ll, _std = foldwise_neg_logloss(metrics)
                scores[(kind, view, model_name)] = float(neg_ll)
                logger.info(
                    "LogLoss %s %s %s -LL=%.4f F1=%.4f",
                    kind,
                    view,
                    model_name,
                    neg_ll,
                    metrics.macro_f1_mean,
                )
    rows = []
    for view in VIEWS:
        for model_name in MODELS:
            parts = additive_decomposition(
                scores[("original", view, model_name)],
                scores[("shuffled", view, model_name)],
                scores[("ft", view, model_name)],
                scores[("iaaft", view, model_name)],
            )
            if not decomposition_is_consistent(parts):
                raise RuntimeError(f"Log-loss decomposition failed for {view} {model_name}")
            rows.append({"family": view, "model": model_name, **parts})
    return pd.DataFrame(rows)


def headroom_from_published(path: Path) -> pd.DataFrame:
    """Headroom of the published Macro-F1 decomposition, unrounded."""
    table = pd.read_csv(path)
    rows = []
    for record in table.to_dict(orient="records"):
        f1_orig = float(record["macro_f1_original"])
        f1_iaaft = float(record["macro_f1_iaaft"])
        delta_nl = float(record["delta_nonlinear"])
        identity = f1_orig - delta_nl
        if abs(identity - f1_iaaft) > 1e-8:
            raise RuntimeError(
                f"Published F1 identity failed for {record['family']} {record['model']}"
            )
        margin = 1.0 - f1_iaaft
        rows.append(
            {
                "family": record["family"],
                "model": record["model"],
                "f1_original": f1_orig,
                "f1_shuffled": float(record["macro_f1_shuffled"]),
                "f1_ft": float(record["macro_f1_ft"]),
                "f1_iaaft": f1_iaaft,
                "delta_T": float(record["delta_T"]),
                "delta_lin": float(record["delta_linear"]),
                "delta_iaaft_ft": float(record["delta_iaaft_minus_ft"]),
                "delta_nl": delta_nl,
                "headroom": margin,
                "fraction_closed": headroom_fraction(delta_nl, f1_iaaft),
            }
        )
    return pd.DataFrame(rows)


def reproduction_lock(
    bundle: pd.DataFrame,
    columns: Sequence[str],
    published: pd.DataFrame,
    config: SurrogateAuditConfig,
) -> pd.DataFrame:
    """Refit the Table 6 binary AUROC. Three-decimal values must match."""
    models = _make_models(config.audit.seed, rf_n_jobs=1)
    rows = []
    for regime in RQ3_REGIMES:
        subset = _binary_subset(bundle, regime, PRIMARY_R)
        for view in VIEWS:
            prepared = prepare_binary_matrix(subset, columns, view, config)
            if prepared is None:
                raise RuntimeError(f"No features for {regime} {view}")
            x, y, _realization = prepared
            for model_name, model in models.items():
                auroc = stock_binary_auroc(x, y, model)
                published_row = published[
                    (published["regime"] == regime)
                    & (published["family"] == view)
                    & (published["model"] == model_name)
                ]
                if published_row.empty:
                    raise RuntimeError(f"Published AUROC missing for {regime} {view} {model_name}")
                published_value = float(published_row["auroc_mean"].iloc[0])
                match = round_half_up(auroc, 3) == round_half_up(published_value, 3)
                rows.append(
                    {
                        "regime": regime,
                        "family": view,
                        "model": model_name,
                        "recomputed": auroc,
                        "published": published_value,
                        "match": bool(match),
                    }
                )
                if model_name == "random_forest" and not match:
                    raise RuntimeError(
                        f"Table 6 lock failed for {regime} {view}: "
                        f"recomputed {auroc:.6f} vs published {published_value:.6f}"
                    )
    frame = pd.DataFrame(rows)
    n_match = int(frame.loc[frame["model"] == "random_forest", "match"].sum())
    logger.info("Table 6 RF lock %d/%d", n_match, len(RQ3_REGIMES) * len(VIEWS))
    return frame


def dhvg_table(
    bundle_long: pd.DataFrame,
    extracted: pd.DataFrame,
    *,
    n_realizations: int,
    regimes: Sequence[str],
) -> pd.DataFrame:
    """Paired Wilcoxon of ``kl_inout`` for original versus IAAFT."""
    rows: list[dict[str, Any]] = []
    for regime in regimes:
        if regime in RQ3_REGIMES:
            base = bundle_long[
                (bundle_long["dataset_id"] == regime)
                & bundle_long["surrogate_kind"].isin(BINARY_KINDS)
                & (bundle_long["realization"] < min(n_realizations, PRIMARY_R))
            ]
            rows.extend(base.to_dict(orient="records"))
            extra = extracted[
                (extracted["dataset_id"] == regime)
                & (extracted["realization"] >= PRIMARY_R)
                & (extracted["realization"] < n_realizations)
            ]
        else:
            extra = extracted[
                (extracted["dataset_id"] == regime)
                & (extracted["realization"] < n_realizations)
            ]
        for record in extra.to_dict(orient="records"):
            rows.append(
                {
                    "dataset_id": record["dataset_id"],
                    "regime": REGIME_LABELS.get(str(record["dataset_id"]), "periodic"),
                    "realization": int(record["realization"]),
                    "surrogate_kind": record["surrogate_kind"],
                    "i_dir": float(record["i_dir"]),
                    "kl_inout": float(record["kl_inout"]),
                    "kl_source": "control_extraction",
                }
            )
    long_frame = pd.DataFrame(rows)
    summary = summarize_dhvg_irreversibility(long_frame)
    keep = summary[
        (summary["metric"] == "dHVG__kl_inout") & (summary["contrast"] == "iaaft")
    ].copy()
    keep.insert(0, "n_realizations", int(n_realizations))
    return keep


def _permutation_checkpoint(config: RQ3ControlConfig, regime: str, view: str, model: str) -> Path:
    return config.output_dir / "permutation_cells" / f"{regime}__{view}__{model}.json"


def _permute_one_cell(payload: dict[str, Any]) -> dict[str, Any]:
    path = Path(payload["checkpoint"])
    if path.exists() and not payload["overwrite"]:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if int(saved.get("n_permutations", 0)) == int(payload["n_permutations"]):
            saved["t_null"] = np.asarray(saved["t_null"], dtype=float)
            return saved
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=int)
    realization = np.asarray(payload["realization"], dtype=int)
    model = None
    if payload["model_name"] == "logistic":
        model = _make_models(int(payload["cv_seed"]), rf_n_jobs=1)["logistic"]
    t0 = time.perf_counter()
    result = permute_binary_auroc(
        x,
        y,
        realization,
        model_name=str(payload["model_name"]),
        model=model,
        n_permutations=int(payload["n_permutations"]),
        perm_seed=int(payload["perm_seed"]),
        n_splits=int(payload["n_splits"]),
        cv_seed=int(payload["cv_seed"]),
    )
    result.update(
        {
            "regime": payload["regime"],
            "family": payload["view"],
            "model": payload["model_name"],
            "seconds": time.perf_counter() - t0,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(result)
    serializable["t_null"] = [float(v) for v in result["t_null"]]
    path.write_text(json.dumps(serializable), encoding="utf-8")
    logger.info(
        "Permutation %s %s %s p_right=%.4f null_mean=%.3f (%.1fs)",
        payload["regime"],
        payload["view"],
        payload["model_name"],
        result["p_right"],
        result["null_mean"],
        result["seconds"],
    )
    return result


def run_permutations(
    bundle: pd.DataFrame,
    extracted: pd.DataFrame,
    columns: Sequence[str],
    config: RQ3ControlConfig,
) -> pd.DataFrame:
    """Right-tailed permutations at ``R=primary_r`` for the seven regimes and the DFT bin."""
    from joblib import Parallel, delayed

    surrogate_config = paper_surrogate_config(n_realizations=config.primary_r)
    regimes = list(RQ3_REGIMES) + [VARIANT_BIN]
    payloads: list[dict[str, Any]] = []
    for regime_index, regime in enumerate(regimes):
        frame = assemble_binary_frame(bundle, extracted, regime, config.primary_r)
        for view_index, view in enumerate(VIEWS):
            prepared = prepare_binary_matrix(frame, columns, view, surrogate_config)
            if prepared is None:
                raise RuntimeError(f"Cannot permute {regime} {view}")
            x, y, realization = prepared
            if view == "visibility" and regime in {VARIANT_BIN, "arma_correlated"}:
                stock = _make_models(config.seed, rf_n_jobs=1)["random_forest"]
                reference = stock_binary_auroc(x, y, stock)
                fast = fast_forest_auroc(x, y)
                if abs(reference - fast) > 1e-9:
                    raise RuntimeError(
                        f"Fast forest diverges on {regime} {view}: {fast} vs {reference}"
                    )
            for model_index, model_name in enumerate(MODELS):
                payloads.append(
                    {
                        "x": x,
                        "y": y,
                        "realization": realization,
                        "regime": regime,
                        "view": view,
                        "model_name": model_name,
                        "n_permutations": config.n_permutations,
                        "perm_seed": permutation_seed(regime_index, view_index, model_index),
                        "n_splits": config.n_folds,
                        "cv_seed": config.seed,
                        "checkpoint": str(
                            _permutation_checkpoint(config, regime, view, model_name)
                        ),
                        "overwrite": config.overwrite_cache,
                    }
                )
    logger.info(
        "Running %d permutation cells, B=%d, workers=%d",
        len(payloads),
        config.n_permutations,
        config.n_workers,
    )
    if config.n_workers > 1:
        results = Parallel(n_jobs=config.n_workers)(
            delayed(_permute_one_cell)(payload) for payload in payloads
        )
    else:
        results = [_permute_one_cell(payload) for payload in payloads]
    rows = []
    for result in results:
        rows.append(
            {
                "regime": result["regime"],
                "family": result["family"],
                "model": result["model"],
                "n_realizations": config.primary_r,
                "n_permutations": result["n_permutations"],
                "t_obs": result["t_obs"],
                "null_mean": result["null_mean"],
                "p_right": result["p_right"],
                "p_two_sided": result["p_two_sided"],
                "n_ge": result["n_ge"],
            }
        )
    return pd.DataFrame(rows)


def variant_gap_table(config: RQ3ControlConfig) -> pd.DataFrame:
    """Clean periodic-extension gap of the three quasiperiodic arms."""
    rows = []
    for variant, n_realizations in (
        (PHYSIC_ID, config.primary_r),
        (VARIANT_BIN, config.stability_r),
        (VARIANT_ENDPOINT, config.primary_r),
    ):
        gaps = []
        costs = []
        for realization in range(n_realizations):
            _values, meta = clean_variant_series(
                variant,
                realization,
                n_steps=config.n_steps,
                base_seed=config.seed,
            )
            gaps.append(abs(float(meta["gap"])))
            if np.isfinite(meta["endpoint_j"]):
                costs.append(float(meta["endpoint_j"]))
        rows.append(
            {
                "variant": variant,
                "n_realizations": n_realizations,
                "median_abs_gap": float(np.median(gaps)),
                "max_abs_gap": float(np.max(gaps)),
                "median_endpoint_j": float(np.median(costs)) if costs else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _png_b64(path: Path) -> str:
    import base64

    return base64.b64encode(path.read_bytes()).decode("ascii")


def _place_panel_heading(ax: plt.Axes, letter: str, title: str) -> None:
    """Bold panel letter and title in a strip above the data axes."""
    ax.text(
        0.0,
        0.98,
        letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        color="#1c1a16",
        ha="left",
        va="top",
        clip_on=False,
    )
    ax.text(
        0.09,
        0.98,
        title,
        transform=ax.transAxes,
        fontsize=10,
        color="#1c1a16",
        ha="left",
        va="top",
        clip_on=False,
    )


def render_figure_s11(
    auroc: pd.DataFrame,
    gaps: pd.DataFrame,
    path: Path,
) -> Path:
    """Two-panel figure: leakage collapse, and linear-control convergence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.6, 4.7))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.30, 1.20, 0.55],
        hspace=0.62,
        wspace=0.36,
        left=0.09,
        right=0.985,
        top=0.98,
        bottom=0.02,
    )
    heads = [fig.add_subplot(grid[0, column]) for column in range(2)]
    axes = [fig.add_subplot(grid[1, column]) for column in range(2)]
    foot = fig.add_subplot(grid[2, 1])
    for spare in (*heads, foot):
        spare.set_axis_off()
    rf = auroc[(auroc["model"] == "random_forest") & (auroc["splitter"] == "stratified")]
    families = list(VIEWS)
    x = np.arange(len(families))
    width = 0.25
    arms = (
        (PHYSIC_ID, PRIMARY_R, "#1b3a4b", "Canonical"),
        (VARIANT_BIN, PRIMARY_R, "#0f5c4c", "DFT bin"),
        (VARIANT_ENDPOINT, PRIMARY_R, "#c47b2b", "Endpoint"),
    )
    ax = axes[0]
    for offset, (regime, n_realizations, color, label) in enumerate(arms):
        block = rf[(rf["regime"] == regime) & (rf["n_realizations"] == n_realizations)]
        values = [
            float(block.loc[block["family"] == family, "auroc"].iloc[0])
            if not block.loc[block["family"] == family].empty
            else np.nan
            for family in families
        ]
        ax.bar(x + (offset - 1) * width, values, width=width, color=color, label=label)
    ax.axhline(0.5, color="#888888", lw=0.8, ls="--")
    ax.set_xticks(x, ["Vis.", "Trans.", "Prox.", "Sim.", "Full"])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Original vs IAAFT AUROC")
    _place_panel_heading(heads[0], "(a)", r"Quasiperiodic, $R=20$, RF")
    handles, labels = ax.get_legend_handles_labels()
    heads[0].legend(
        handles,
        labels,
        frameon=False,
        fontsize=7.5,
        loc="lower center",
        ncol=3,
        borderaxespad=0.0,
    )

    ax = axes[1]
    controls = (
        ("white_noise", "White noise"),
        ("arma_correlated", "Correlated ARMA"),
        (VARIANT_BIN, "Quasiperiodic-bin"),
    )
    markers = {"stratified": "o", "pair_grouped": "D"}
    for regime, label in controls:
        for splitter, marker in markers.items():
            block = auroc[
                (auroc["regime"] == regime)
                & (auroc["model"] == "random_forest")
                & (auroc["family"] == "full")
                & (auroc["splitter"] == splitter)
            ].sort_values("n_realizations")
            if block.empty:
                continue
            ax.plot(
                block["n_realizations"],
                block["auroc"],
                marker=marker,
                label=f"{label}, {splitter.replace('_', ' ')}",
            )
    ax.axhline(0.5, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel(r"Realizations $R$")
    ax.set_ylabel("Full-matrix AUROC")
    _place_panel_heading(heads[1], "(b)", "Linear controls, RF")
    handles, labels = ax.get_legend_handles_labels()
    foot.legend(
        handles,
        labels,
        frameon=False,
        fontsize=6.5,
        loc="center",
        ncol=2,
        borderaxespad=0.0,
    )
    del gaps
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if path.suffix == ".pdf":
        fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def write_html(config: RQ3ControlConfig, summary: str, figure: Path) -> Path:
    """Self-contained HTML report with the summary and the embedded figure."""
    image = ""
    png = figure.with_suffix(".png")
    if png.exists():
        image = (
            "<section><h2>Figure S11</h2>"
            f"<img alt='Figure S11' src='data:image/png;base64,{_png_b64(png)}'/></section>"
        )
    page = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/>
<title>RQ3 causal controls</title>
<style>
body {{ font-family: "IBM Plex Sans", "Segoe UI", sans-serif; margin: 1.5rem auto; max-width: 1100px; color: #1c1a16; }}
pre {{ background: #f7f5f1; padding: 1rem; overflow-x: auto; font-size: 0.78rem; line-height: 1.35; }}
img {{ width: 100%; }}
</style></head>
<body>
<h1>RQ3 causal and finite-sample controls</h1>
<p>Primary cell N={config.n_steps}, SNR={config.snr_db:.0f} dB, R={config.primary_r} is read-only.
Stability replica R={config.stability_r}. Right-tailed paired permutations B={config.n_permutations}.</p>
<section><h2>Numerical summary</h2><pre>{html.escape(summary)}</pre></section>
{image}
</body></html>
"""
    path = config.output_dir / "rq3_causal_controls.html"
    path.write_text(page, encoding="utf-8")
    return path


def _fmt(value: float, digits: int = 3) -> str:
    """Three-decimal display using half-to-even, matching Table 6."""
    if not np.isfinite(value):
        return "---"
    from decimal import Decimal, ROUND_HALF_EVEN

    quantum = Decimal("1").scaleb(-int(digits))
    decimal_value = Decimal(format(float(value), "f"))
    return format(decimal_value.quantize(quantum, rounding=ROUND_HALF_EVEN), "f")


def _p_tex(value: float) -> str:
    if not np.isfinite(value):
        return "---"
    if value < 1e-3:
        mantissa, exponent = f"{value:.1e}".split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"
    return _fmt(value, 3)


def write_table_s9(config: RQ3ControlConfig, tables: dict[str, pd.DataFrame], path: Path) -> Path:
    """Write Table S9 with RF and LR in every displayed cell.

    Each numeric cell is ``RF / LR``. Panel C reports the Full view for every
    regime and the Visibility view for the linear controls and both
    quasiperiodic variants, which is where a finite-sample false positive
    would appear.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    auroc = tables["auroc"]
    headroom = tables["headroom"]
    logloss = tables["logloss"]
    perm = tables["permutation"]
    dhvg = tables["dhvg"]
    stability = int(config.stability_r)
    display = [
        "white_noise",
        "arma_correlated",
        PHYSIC_ID,
        VARIANT_BIN,
        "lorenz",
        "rossler",
        "henon",
        "logistic",
    ]
    labels = {
        "white_noise": "White noise",
        "arma_correlated": "Correlated ARMA",
        PHYSIC_ID: "Quasiperiodic",
        VARIANT_BIN: "Quasiperiodic-bin",
        "lorenz": "Lorenz flow",
        "rossler": r"R\"ossler flow",
        "henon": r"H\'enon map",
        "logistic": "Full logistic map",
    }
    focus = ["white_noise", "arma_correlated", PHYSIC_ID, VARIANT_BIN]

    def _au(
        regime: str,
        family: str,
        n_realizations: int,
        model: str,
        splitter: str = "stratified",
    ) -> float:
        hit = auroc[
            (auroc["regime"] == regime)
            & (auroc["family"] == family)
            & (auroc["model"] == model)
            & (auroc["n_realizations"] == n_realizations)
            & (auroc["splitter"] == splitter)
        ]
        if hit.empty:
            return float("nan")
        return float(hit["auroc"].iloc[0])

    def _pair_au(
        regime: str,
        family: str,
        n_realizations: int,
        splitter: str = "stratified",
    ) -> str:
        return (
            _fmt(_au(regime, family, n_realizations, "random_forest", splitter))
            + " / "
            + _fmt(_au(regime, family, n_realizations, "logistic", splitter))
        )

    def _perm_value(regime: str, family: str, model: str, column: str) -> float:
        hit = perm[
            (perm["regime"] == regime) & (perm["family"] == family) & (perm["model"] == model)
        ]
        if hit.empty or column not in hit.columns:
            return float("nan")
        return float(hit[column].iloc[0])

    def _pair_perm(regime: str, family: str, column: str, as_p: bool = False) -> str:
        formatter = _p_tex if as_p else _fmt
        return (
            formatter(_perm_value(regime, family, "random_forest", column))
            + " / "
            + formatter(_perm_value(regime, family, "logistic", column))
        )

    def _head(family: str, model: str, column: str) -> float:
        hit = headroom[(headroom["family"] == family) & (headroom["model"] == model)]
        return float(hit[column].iloc[0])

    def _loss(family: str, model: str, column: str) -> float:
        hit = logloss[(logloss["family"] == family) & (logloss["model"] == model)]
        return float(hit[column].iloc[0])

    def _pair_frame(frame_get, family: str, column: str) -> str:
        return _fmt(frame_get(family, "random_forest", column)) + " / " + _fmt(
            frame_get(family, "logistic", column)
        )

    lines = [
        "% Auto-generated by tsg.audit.rq3_causal_controls. Do not edit by hand.",
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\caption{Causal and finite-sample controls for surrogate testing (RQ3). "
        r"Every score is RF / LR. "
        r"Panel~A compares the canonical quasiperiodic tone with the DFT-bin tone "
        r"and the endpoint-matched crop. "
        r"Panel~B reports the unrounded IAAFT floor, the residual headroom "
        r"$1-\mathrm{F1}_{\mathrm{iaaft}}$, the fraction of that headroom closed by "
        r"$\Delta_{\mathrm{NL}}$ (negative when the IAAFT score exceeds the original), "
        r"and the same additive split on $-\mathrm{LogLoss}_{\mathrm{OOF}}$. "
        r"Panel~C is the Original-versus-IAAFT AUROC at $R=20$ (stratified, as in Table~6), "
        r"its right-tailed paired permutation $p$-value and null mean, the "
        r"realization-grouped AUROC, and the $R=" + str(stability) + r"$ replica.}",
        r"\label{tab:S9}",
        r"\vspace{0.4em}",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\textit{Panel A: Quasiperiodic spectral-leakage control (RF / LR)}\par",
        r"\vspace{0.3em}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r@{}}",
        r"\toprule",
        r"Family & Canonical $R=20$ & DFT bin $R=20$ & Endpoint $R=20$ & Canonical $R="
        + str(stability)
        + r"$ & DFT bin $R="
        + str(stability)
        + r"$ \\",
        r"\midrule",
    ]
    for family in VIEWS:
        lines.append(
            " & ".join(
                [
                    family.capitalize(),
                    _pair_au(PHYSIC_ID, family, PRIMARY_R),
                    _pair_au(VARIANT_BIN, family, PRIMARY_R),
                    _pair_au(VARIANT_ENDPOINT, family, PRIMARY_R),
                    _pair_au(PHYSIC_ID, family, stability),
                    _pair_au(VARIANT_BIN, family, stability),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\vspace{0.7em}",
            r"\textit{Panel B1: Macro-F1 headroom (RF / LR)}\par",
            r"\vspace{0.3em}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r@{}}",
            r"\toprule",
            r"Family & $\mathrm{F1}_{\mathrm{iaaft}}$ & Headroom $1-\mathrm{F1}_{\mathrm{iaaft}}$ "
            r"& $\Delta_{\mathrm{NL}}/(1-\mathrm{F1}_{\mathrm{iaaft}})$ \\",
            r"\midrule",
        ]
    )
    for family in VIEWS:
        lines.append(
            " & ".join(
                [
                    family.capitalize(),
                    _pair_frame(_head, family, "f1_iaaft"),
                    _pair_frame(_head, family, "headroom"),
                    _pair_frame(_head, family, "fraction_closed"),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\vspace{0.7em}",
            r"\textit{Panel B2: $-\mathrm{LogLoss}_{\mathrm{OOF}}$ decomposition (RF / LR)}\par",
            r"\vspace{0.3em}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r r@{}}",
            r"\toprule",
            r"Family & $-\mathrm{LL}_{\mathrm{orig}}$ & $-\mathrm{LL}_{\mathrm{shuf}}$ & "
            r"$\Delta_{T}^{(\mathrm{LL})}$ & $\Delta_{\mathrm{lin}}^{(\mathrm{LL})}$ & "
            r"$\Delta_{(\mathrm{IAAFT}-\mathrm{FT})}^{(\mathrm{LL})}$ & $\Delta_{\mathrm{NL}}^{(\mathrm{LL})}$ \\",
            r"\midrule",
        ]
    )
    for family in VIEWS:
        lines.append(
            " & ".join(
                [
                    family.capitalize(),
                    _pair_frame(_loss, family, "score_original"),
                    _pair_frame(_loss, family, "score_shuffled"),
                    _pair_frame(_loss, family, "delta_T"),
                    _pair_frame(_loss, family, "delta_lin"),
                    _pair_frame(_loss, family, "delta_iaaft_ft"),
                    _pair_frame(_loss, family, "delta_nl"),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\vspace{0.7em}",
            r"\textit{Panel C: Finite-sample stability, Full view (RF / LR)}\par",
            r"\vspace{0.3em}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r@{}}",
            r"\toprule",
            r"Regime & Stratified $R=20$ & $p_{\mathrm{right}}$ & $\bar{T}_{\mathrm{null}}$ & "
            r"Grouped $R=20$ & Stratified $R=" + str(stability) + r"$ \\",
            r"\midrule",
        ]
    )

    def _stability_row(regime: str, family: str) -> str:
        return (
            " & ".join(
                [
                    labels[regime],
                    _pair_au(regime, family, PRIMARY_R),
                    _pair_perm(regime, family, "p_right", as_p=True),
                    _pair_perm(regime, family, "null_mean"),
                    _pair_au(regime, family, PRIMARY_R, "pair_grouped"),
                    _pair_au(regime, family, stability),
                ]
            )
            + r" \\"
        )

    for regime in display:
        lines.append(_stability_row(regime, "full"))
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\vspace{0.7em}",
            r"\textit{Panel C, continued: Visibility on the linear controls and both quasiperiodic variants (RF / LR)}\par",
            r"\vspace{0.3em}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r@{}}",
            r"\toprule",
            r"Regime & Stratified $R=20$ & $p_{\mathrm{right}}$ & $\bar{T}_{\mathrm{null}}$ & "
            r"Grouped $R=20$ & Stratified $R=" + str(stability) + r"$ \\",
            r"\midrule",
        ]
    )
    for regime in focus:
        lines.append(_stability_row(regime, "visibility"))
    dhvg_bits = []
    if not dhvg.empty and "p_value" in dhvg.columns:
        for regime in display:
            block = dhvg[(dhvg["regime"] == regime) & (dhvg["n_realizations"] == stability)]
            if block.empty:
                continue
            dhvg_bits.append(f"{labels[regime]} {_p_tex(float(block['p_value'].iloc[0]))}")
    dhvg_sentence = ""
    if dhvg_bits:
        dhvg_sentence = (
            f" Paired Wilcoxon $p$-values of $D_{{\\mathrm{{KL}}}}^{{(\\mathrm{{dHVG}})}}$ "
            f"at $R={stability}$: " + "; ".join(dhvg_bits) + "."
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\par\smallskip",
            r"{\raggedright\footnotesize ",
            "Cells are Random Forest / logistic regression. "
            "The endpoint crop minimizes Eq.~(S34) on the clean length-$2N$ series before Eq.~(S2). "
            "Permutation $p$-values are right-tailed, $(1+\\#\\{T_b\\ge T_{\\mathrm{obs}}\\})/(B+1)$, "
            f"$B={config.n_permutations}$; $\\bar T_{{\\mathrm{{null}}}}$ is the mean permutation AUROC. "
            "Grouped folds keep the original and IAAFT copies of each realization together. "
            "The remaining family views are in the archived evaluation tables."
            + dhvg_sentence
            + r"\par}",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _limit_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, "1")


class RQ3CausalControlPipeline:
    """Run the three RQ3 controls and write their tables, figure, and HTML report."""

    def __init__(self, config: RQ3ControlConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        _limit_threads()
        config = self.config
        config.output_dir.mkdir(parents=True, exist_ok=True)
        (config.output_dir / "tables").mkdir(parents=True, exist_ok=True)
        bundle_resolved = config.bundle_dir.resolve()
        if config.output_dir.resolve() == bundle_resolved or bundle_resolved in config.output_dir.resolve().parents:
            raise RuntimeError("Refusing to write the RQ3 controls into the primary-cell bundle")

        pilot = {
            "cpu_count": os.cpu_count(),
            "workers": config.n_workers,
            "pilot_job": "quasiperiodic r=0 iaaft",
            "pilot_job_seconds": PILOT_JOB_SECONDS,
            "pilot_stock_permutation_cell_seconds": PILOT_STOCK_CELL_SECONDS,
            "pilot_fast_forest_fit_seconds": PILOT_FAST_FIT_SECONDS,
            "stability_r": config.stability_r,
            "n_permutations": config.n_permutations,
            "decision": (
                "R=80 extraction exceeds 15 min on 3 workers, so the replica uses R=60. "
                "B=1000 does not finish under 20 min, so the permutation uses B=500. "
                "The fast forest matches RandomForestClassifier probabilities bit for bit."
            ),
        }
        atomic_write_json(config.output_dir / "pilot_decision.json", pilot)

        surrogate_config = paper_surrogate_config(n_realizations=config.primary_r)
        bundle, columns = _bundle_frame(config)
        published = pd.read_csv(config.published_tables / "auroc_binary.csv")
        lock = reproduction_lock(bundle, columns, published, surrogate_config)
        save_table_csv(config.output_dir / "tables" / "reproduction_lock.csv", lock)
        headroom = headroom_from_published(config.published_tables / "delta_T_decomposed.csv")
        save_table_csv(config.output_dir / "tables" / "panel_b_headroom.csv", headroom)
        logloss = multiclass_logloss_decomposition(bundle, columns, surrogate_config)
        save_table_csv(config.output_dir / "tables" / "panel_b_logloss.csv", logloss)

        logger.info("SCORES_READY headroom, log-loss, and Table 6 lock")
        extracted = load_or_extract(config)
        models = _make_models(config.seed, rf_n_jobs=1)
        auroc_rows: list[dict[str, Any]] = []
        panels = [
            (PHYSIC_ID, config.primary_r),
            (VARIANT_BIN, config.primary_r),
            (VARIANT_ENDPOINT, config.primary_r),
        ]
        for regime in list(RQ3_REGIMES) + [VARIANT_BIN]:
            panels.append((regime, config.stability_r))
        # primary stratified/grouped for the seven regimes (bundle only)
        for regime in RQ3_REGIMES:
            frame = assemble_binary_frame(bundle, extracted, regime, config.primary_r)
            auroc_rows.extend(
                score_binary_panel(
                    frame,
                    columns,
                    regime=regime,
                    n_realizations=config.primary_r,
                    config=surrogate_config,
                    models=models,
                )
            )
        seen = {(regime, n) for regime, n in ((r, config.primary_r) for r in RQ3_REGIMES)}
        for regime, n_realizations in panels:
            if (regime, n_realizations) in seen:
                continue
            seen.add((regime, n_realizations))
            frame = assemble_binary_frame(bundle, extracted, regime, n_realizations)
            auroc_rows.extend(
                score_binary_panel(
                    frame,
                    columns,
                    regime=regime,
                    n_realizations=n_realizations,
                    config=surrogate_config,
                    models=models,
                )
            )
        auroc = pd.DataFrame(auroc_rows)
        save_table_csv(config.output_dir / "tables" / "binary_auroc.csv", auroc)
        logger.info("POINT_ESTIMATES_READY binary AUROC rows=%d", len(auroc))

        long_path = config.published_tables / "dhvg_irreversibility_long.csv"
        bundle_long = pd.read_csv(long_path)
        dhvg_parts = [
            dhvg_table(bundle_long, extracted, n_realizations=config.primary_r, regimes=list(RQ3_REGIMES) + [VARIANT_BIN, VARIANT_ENDPOINT]),
            dhvg_table(bundle_long, extracted, n_realizations=config.stability_r, regimes=list(RQ3_REGIMES) + [VARIANT_BIN]),
        ]
        dhvg = pd.concat(dhvg_parts, ignore_index=True)
        save_table_csv(config.output_dir / "tables" / "dhvg_wilcoxon.csv", dhvg)
        gaps = variant_gap_table(config)
        save_table_csv(config.output_dir / "tables" / "endpoint_gaps.csv", gaps)

        permutation = run_permutations(bundle, extracted, columns, config)
        save_table_csv(config.output_dir / "tables" / "permutation_summary.csv", permutation)

        figure_dir = config.output_dir / "figures"
        figure = render_figure_s11(auroc, gaps, figure_dir / "Figure_S11.pdf")
        manuscript_fig = _REPO_ROOT / "paper" / "latex" / "figures" / "Figure_S11.pdf"
        manuscript_fig.parent.mkdir(parents=True, exist_ok=True)
        manuscript_fig.write_bytes(figure.read_bytes())
        png = figure.with_suffix(".png")
        if png.exists():
            (manuscript_fig.with_suffix(".png")).write_bytes(png.read_bytes())

        tables = {
            "auroc": auroc,
            "headroom": headroom,
            "logloss": logloss,
            "permutation": permutation,
            "dhvg": dhvg,
        }
        tex_path = _REPO_ROOT / "paper" / "latex" / "generated" / "table_s9.tex"
        write_table_s9(config, tables, tex_path)
        summary = _summary_text(config, headroom, logloss, auroc, permutation, dhvg, gaps)
        (config.output_dir / "summary.txt").write_text(summary, encoding="utf-8")
        write_html(config, summary, figure)
        logger.info("RQ3 controls written to %s", config.output_dir)
        return {"summary": summary, "stability_r": config.stability_r}


def _summary_text(
    config: RQ3ControlConfig,
    headroom: pd.DataFrame,
    logloss: pd.DataFrame,
    auroc: pd.DataFrame,
    permutation: pd.DataFrame,
    dhvg: pd.DataFrame,
    gaps: pd.DataFrame,
) -> str:
    def cell(regime: str, family: str, n_realizations: int, splitter: str = "stratified") -> str:
        hit = auroc[
            (auroc["regime"] == regime)
            & (auroc["family"] == family)
            & (auroc["model"] == "random_forest")
            & (auroc["n_realizations"] == n_realizations)
            & (auroc["splitter"] == splitter)
        ]
        if hit.empty:
            return "nan"
        return f"{float(hit['auroc'].iloc[0]):.3f}"

    lines = [
        f"R_primary={config.primary_r} R_stability={config.stability_r} B={config.n_permutations}",
        "Headroom RF fraction_closed:",
    ]
    for record in headroom[headroom["model"] == "random_forest"].to_dict(orient="records"):
        lines.append(
            f"  {record['family']}: F1_iaaft={record['f1_iaaft']:.4f} "
            f"headroom={record['headroom']:.4f} fraction={record['fraction_closed']:.4f}"
        )
    lines.append("LogLoss RF delta_nl:")
    for record in logloss[logloss["model"] == "random_forest"].to_dict(orient="records"):
        lines.append(
            f"  {record['family']}: -LL_orig={record['score_original']:.4f} "
            f"delta_nl={record['delta_nl']:.4f}"
        )
    lines.append("Quasiperiodic Full RF stratified:")
    for regime, n_realizations in (
        (PHYSIC_ID, PRIMARY_R),
        (VARIANT_BIN, PRIMARY_R),
        (VARIANT_ENDPOINT, PRIMARY_R),
        (PHYSIC_ID, config.stability_r),
        (VARIANT_BIN, config.stability_r),
    ):
        lines.append(f"  {regime} R={n_realizations}: {cell(regime, 'full', n_realizations)}")
    lines.append("Permutation RF full p_right / null_mean:")
    block = permutation[(permutation["model"] == "random_forest") & (permutation["family"] == "full")]
    for record in block.to_dict(orient="records"):
        lines.append(
            f"  {record['regime']}: p={record['p_right']:.4f} null={record['null_mean']:.3f} "
            f"T={record['t_obs']:.3f}"
        )
    lines.append("dHVG p at stability R:")
    stable = dhvg[dhvg["n_realizations"] == config.stability_r]
    for record in stable.to_dict(orient="records"):
        lines.append(f"  {record['regime']}: p={record['p_value']:.3e}")
    lines.append("Gaps:")
    for record in gaps.to_dict(orient="records"):
        lines.append(
            f"  {record['variant']}: median |gap|={record['median_abs_gap']:.3e}"
        )
    return "\n".join(lines) + "\n"
