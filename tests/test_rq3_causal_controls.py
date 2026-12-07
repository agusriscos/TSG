"""Algebra and protocol checks for the RQ3 causal controls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tsg.audit.classification import ViewMetrics
from tsg.audit.ensemble import realization_seed
from tsg.audit.rq3_causal_controls import (
    MASTER_SEED,
    N_STEPS,
    VARIANT_BIN,
    additive_decomposition,
    apply_observed_snr,
    apply_pair_swaps,
    clean_variant_series,
    crop_endpoint_match,
    decomposition_is_consistent,
    draw_quasiperiodic,
    endpoint_cost,
    fast_forest_positive_scores,
    foldwise_neg_logloss,
    headroom_fraction,
    pair_grouped_splits,
    periodic_extension_gap,
    permute_binary_auroc,
    right_tailed_pvalue,
    snap_dft_frequencies,
    synthesize_two_tone,
    two_sided_pvalue,
)
from tsg.audit.stress_eval import multiclass_log_loss
from tsg.generators.periodic import Quasiperiodic


def test_draw_replays_the_canonical_generator() -> None:
    seed = realization_seed(MASTER_SEED, "quasiperiodic", 4)
    draw = draw_quasiperiodic(seed, N_STEPS)
    series = Quasiperiodic().generate(N_STEPS, seed=seed)
    values = synthesize_two_tone(draw, N_STEPS, draw.f1, draw.f2)
    assert np.allclose(values, series.values)
    assert draw.phase1 == series.params["phase1"]
    assert draw.amp2 == series.params["amp2"]
    long_draw = draw_quasiperiodic(seed, 2 * N_STEPS)
    long_values = synthesize_two_tone(long_draw, 2 * N_STEPS, long_draw.f1, long_draw.f2)
    assert np.allclose(long_values[:N_STEPS], values)


def test_dft_bins_are_distinct_integers_and_kill_the_extension_gap() -> None:
    seed = realization_seed(MASTER_SEED, "quasiperiodic", 1)
    draw = draw_quasiperiodic(seed, N_STEPS)
    k1, k2, f1p, f2p = snap_dft_frequencies(draw.f1, draw.f2, N_STEPS)
    assert k1 != k2
    assert abs(f1p * N_STEPS - k1) < 1e-12
    assert abs(f2p * N_STEPS - k2) < 1e-12
    assert abs(periodic_extension_gap(draw, N_STEPS, f1p, f2p)) < 1e-8
    forced_k1, forced_k2, _, _ = snap_dft_frequencies(30.0 / N_STEPS, 30.4 / N_STEPS, N_STEPS)
    assert forced_k1 == 30
    assert forced_k2 == 31


def test_endpoint_cost_matches_the_dimensionless_functional() -> None:
    x = np.array([0.0, 1.0, 3.0, 0.5, 2.0, 4.0])
    var_x = float(np.var(x))
    dx = np.diff(x)
    var_dx = float(np.var(dx))
    expected = (x[3] - x[0]) ** 2 / var_x + (dx[3] - dx[0]) ** 2 / var_dx
    assert abs(endpoint_cost(x, 0, 3) - expected) < 1e-12
    tone = np.sin(2.0 * np.pi * np.arange(2 * N_STEPS) / N_STEPS)
    crop = crop_endpoint_match(tone, N_STEPS)
    assert crop.cost < 1e-10
    assert crop.values.shape == (N_STEPS,)


def test_noise_stream_is_shared_and_snr_is_exact() -> None:
    seed_series = np.sin(np.linspace(0.0, 8.0, N_STEPS))
    other = np.linspace(-1.0, 2.0, N_STEPS)
    noisy_a = apply_observed_snr(seed_series, realization=3)
    noisy_b = apply_observed_snr(other, realization=3)
    scale_a = np.sqrt(np.var(seed_series) / 10.0 ** (20.0 / 10.0))
    scale_b = np.sqrt(np.var(other) / 10.0 ** (20.0 / 10.0))
    z_a = (noisy_a - seed_series) / scale_a
    z_b = (noisy_b - other) / scale_b
    assert np.allclose(z_a, z_b)
    # Eq. (S2) sets the generating variance. A finite draw does not reproduce it exactly.
    assert abs(float(np.std(z_b, ddof=0)) - 1.0) < 0.05


def test_binned_series_keeps_amplitudes_and_phases() -> None:
    values, meta = clean_variant_series(VARIANT_BIN, 2)
    canonical, canonical_meta = clean_variant_series("quasiperiodic", 2)
    assert meta["k1"] != meta["k2"]
    assert abs(meta["gap"]) < 1e-8
    assert abs(canonical_meta["gap"]) > 1e-4
    assert values.shape == canonical.shape == (N_STEPS,)


def test_negative_headroom_fraction_is_kept() -> None:
    fraction = headroom_fraction(-0.006, 0.948)
    assert fraction < 0.0
    parts = additive_decomposition(0.942, 0.275, 0.708, 0.948)
    assert parts["delta_nl"] < 0.0
    assert decomposition_is_consistent(parts)


def test_logloss_matches_table_s5_clipping_and_natural_base() -> None:
    labels = ["a", "b", "c"]
    uniform = np.full((3, 3), 1.0 / 3.0)
    loss = multiclass_log_loss(labels, uniform, labels=labels)
    assert abs(loss - np.log(3.0)) < 1e-12
    peaked = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    clipped = multiclass_log_loss(labels, peaked, labels=labels)
    assert np.isfinite(clipped)
    assert clipped < 1e-6

    view = ViewMetrics(
        view="full",
        model="random_forest",
        accuracy_mean=1.0,
        accuracy_std=0.0,
        macro_f1_mean=1.0,
        macro_f1_std=0.0,
        f1_by_class={},
        confusion=pd.DataFrame(),
        confusion_normalized=pd.DataFrame(),
        y_true=["b", "a", "c", "a"],
        y_pred=["b", "a", "c", "a"],
        y_proba=np.array(
            [
                [0.1, 0.8, 0.1],
                [0.7, 0.2, 0.1],
                [0.1, 0.1, 0.8],
                [0.6, 0.2, 0.2],
            ]
        ),
        fold_id=np.array([0, 0, 1, 1]),
        class_names=["a", "b", "c"],
    )
    ours, _std = foldwise_neg_logloss(view)
    script_path = Path("scripts/audit_rq2_phase1_diagnostics.py")
    spec = importlib.util.spec_from_file_location("rq2_diag", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference, _std_ref = module._foldwise_neg_logloss(view)
    assert abs(ours - reference) < 1e-12
    assert abs(ours - (-np.log(3.0))) > 1e-6


def test_pair_grouped_folds_keep_twins_and_balance() -> None:
    realization = np.repeat(np.arange(20), 2)
    y = np.tile(np.array([1, 0]), 20)
    splits = pair_grouped_splits(realization, n_splits=5, seed=42)
    assert len(splits) == 5
    seen: list[int] = []
    for train, test in splits:
        assert set(realization[test]).isdisjoint(set(realization[train]))
        for ident in np.unique(realization[test]):
            members = realization[test] == ident
            assert int(members.sum()) == 2
        assert abs(float(np.mean(y[test])) - 0.5) < 1e-12
        seen.extend(int(v) for v in realization[test])
    assert sorted(seen) == sorted(realization.tolist())


def test_permutation_is_right_tailed_and_calls_stratified_kfold(monkeypatch) -> None:
    observed = 0.8
    null = np.array([0.4, 0.9, 0.8, 0.2])
    assert abs(right_tailed_pvalue(observed, null) - 0.6) < 1e-12
    assert abs(two_sided_pvalue(observed, null) - 0.8) < 1e-12
    calls: list[np.ndarray] = []
    real_split = StratifiedKFold.split

    def _spy(self, x, y, groups=None):
        calls.append(np.asarray(y).copy())
        assert self.n_splits == 5
        assert self.shuffle is True
        assert self.random_state == 42
        return real_split(self, x, y, groups)

    monkeypatch.setattr(StratifiedKFold, "split", _spy)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 4))
    y = np.tile(np.array([1, 0]), 10)
    realization = np.repeat(np.arange(10), 2)
    # Make the classes linearly separable so the statistic is finite.
    x[y == 1] += 1.5
    permute_binary_auroc(
        x,
        y,
        realization,
        model_name="logistic",
        model=Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=200, random_state=42),
                ),
            ]
        ),
        n_permutations=2,
        perm_seed=123,
        n_splits=5,
        cv_seed=42,
    )
    assert len(calls) >= 2
    swapped = apply_pair_swaps(y, realization, np.array([True] + [False] * 9))
    assert int(swapped.sum()) == int(y.sum())


def test_fast_forest_matches_sklearn_probabilities() -> None:
    rng = np.random.default_rng(1)
    x_train = rng.normal(size=(24, 5))
    y_train = np.array([0, 1] * 12)
    x_test = rng.normal(size=(8, 5))
    x_train[y_train == 1] += 0.8
    fast = fast_forest_positive_scores(x_train, y_train, x_test, n_estimators=30, seed=7)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=30,
                    class_weight="balanced_subsample",
                    random_state=7,
                    n_jobs=1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    reference = model.predict_proba(x_test)[:, 1]
    assert np.max(np.abs(fast - reference)) == 0.0


def test_endpoint_gap_is_the_cropped_junction() -> None:
    values, meta = clean_variant_series("quasiperiodic_endpoint", 2, n_steps=N_STEPS)
    seed = realization_seed(MASTER_SEED, "quasiperiodic", 2)
    draw = draw_quasiperiodic(seed, 2 * N_STEPS)
    long = synthesize_two_tone(draw, 2 * N_STEPS, draw.f1, draw.f2)
    crop = crop_endpoint_match(long, N_STEPS)
    junction = float(long[crop.t0 + N_STEPS] - long[crop.t0])
    assert abs(meta["gap"] - junction) < 1e-12
    assert abs(meta["endpoint_j"] - crop.cost) < 1e-12
    assert np.allclose(values, crop.values)
    crop_gaps = []
    canonical_gaps = []
    for realization in range(20):
        _series, record = clean_variant_series("quasiperiodic_endpoint", realization, n_steps=N_STEPS)
        crop_gaps.append(abs(float(record["gap"])))
        tone = draw_quasiperiodic(realization_seed(MASTER_SEED, "quasiperiodic", realization), N_STEPS)
        canonical_gaps.append(abs(periodic_extension_gap(tone, N_STEPS, tone.f1, tone.f2)))
    assert float(np.median(crop_gaps)) < float(np.median(canonical_gaps))
