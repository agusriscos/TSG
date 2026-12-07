"""Unit tests for the RQ5 causal controls. The 12-cell grid is not executed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tsg.audit.classification import _evaluate_view, _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.features import TOPOLOGICAL_DESCRIPTOR_IDS
from tsg.audit.health import diagnose_and_clean
from tsg.audit.rq5_causal_controls import (
    CANONICAL_QUARTET,
    GROWTH_STABLE_MAX,
    GROWTH_STRONG,
    GROUP_A,
    GROUP_B,
    GROUP_B_PLUS,
    GROUP_FULL,
    GROUP_KNN,
    PAPER_TOPOLOGICAL_IDS,
    GapPair,
    classify_scenario,
    load_published_phase_f1,
    paper_topological_quartets,
    reproduction_lock_table,
    rho_max_bound,
    round_half_up,
    sample_quartets,
    select_columns,
    summarize_quartet_scores,
)

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_F1 = (
    ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "paper_bundle"
    / "tables"
    / "b5_phase_phase_map_f1.csv"
)


def test_rho_max_matches_the_four_rq5_snr_levels() -> None:
    assert round_half_up(rho_max_bound(None), 3) == "1.000"
    assert round_half_up(rho_max_bound(float("inf")), 3) == "1.000"
    assert round_half_up(rho_max_bound(20.0), 3) == "0.990"
    assert round_half_up(rho_max_bound(10.0), 3) == "0.909"
    assert round_half_up(rho_max_bound(0.0), 3) == "0.500"
    assert rho_max_bound(0.0) == 0.5
    assert abs(rho_max_bound(20.0) - (100.0 / 101.0)) < 1e-12


def test_quartet_enumeration_is_exhaustive_and_ordered() -> None:
    quartets = paper_topological_quartets()
    assert len(quartets) == 210
    assert quartets[0] == PAPER_TOPOLOGICAL_IDS[:4]
    assert quartets[-1] == PAPER_TOPOLOGICAL_IDS[-4:]
    assert CANONICAL_QUARTET in quartets
    assert len(set(quartets)) == 210
    drawn = sample_quartets(30, seed=42)
    assert drawn == sample_quartets(30, seed=42)
    assert len(drawn) == 30
    assert len(set(drawn)) == 30


def test_method_groups_partition_the_eight_methods() -> None:
    assert set(GROUP_A).isdisjoint(GROUP_B)
    assert set(GROUP_A).isdisjoint(GROUP_KNN)
    assert set(GROUP_B).isdisjoint(GROUP_KNN)
    assert set(GROUP_B_PLUS) == set(GROUP_B) | set(GROUP_KNN)
    assert set(GROUP_A) | set(GROUP_B_PLUS) == set(GROUP_FULL)
    assert len(GROUP_FULL) == 8
    directional = set(TOPOLOGICAL_DESCRIPTOR_IDS) - set(PAPER_TOPOLOGICAL_IDS)
    assert directional == {"i_dir", "self_loop_ratio"}


def test_scenario_2_when_both_groups_widen() -> None:
    group_a = GapPair(clean=0.020, snr0=0.100)
    group_b = GapPair(clean=0.040, snr0=0.160)
    quartet_a = GapPair(clean=0.010, snr0=0.090)
    quartet_b = GapPair(clean=0.030, snr0=0.140)
    assert classify_scenario(group_a, group_b, quartet_a, quartet_b) == "scenario_2"


def test_scenario_1_when_only_the_thresholded_group_widens() -> None:
    group_a = GapPair(clean=0.040, snr0=0.050)
    group_b = GapPair(clean=0.030, snr0=0.120)
    quartet_a = GapPair(clean=0.040, snr0=0.045)
    quartet_b = GapPair(clean=0.020, snr0=0.110)
    assert classify_scenario(group_a, group_b, quartet_a, quartet_b) == "scenario_1"


def test_scenario_is_ambiguous_in_the_intermediate_band_or_on_sign_conflict() -> None:
    intermediate = GapPair(clean=0.020, snr0=0.060)
    strong_b = GapPair(clean=0.020, snr0=0.100)
    same = GapPair(clean=0.020, snr0=0.090)
    assert classify_scenario(intermediate, strong_b, same, strong_b) == "ambiguous"

    widened = GapPair(clean=0.020, snr0=0.100)
    reversed_quartet = GapPair(clean=0.100, snr0=0.020)
    assert classify_scenario(widened, strong_b, reversed_quartet, strong_b) == "ambiguous"

    barely_stable = GapPair(clean=0.0, snr0=GROWTH_STABLE_MAX)
    strong = GapPair(clean=0.0, snr0=GROWTH_STRONG)
    assert barely_stable.growth == GROWTH_STABLE_MAX
    assert classify_scenario(barely_stable, strong, barely_stable, strong) == "ambiguous"


def test_out_of_sample_canonical_quartet_does_not_enter_the_median() -> None:
    rows = []
    for score in (0.40, 0.50, 0.60):
        for model in ("random_forest", "logistic"):
            rows.append(
                {
                    "N": 1500,
                    "SNR": "inf",
                    "group": "A",
                    "model": model,
                    "quartet": f"q{score}",
                    "macro_f1_mean": score,
                    "n_features_clean": 8,
                    "in_sample": True,
                }
            )
    rows.append(
        {
            "N": 1500,
            "SNR": "inf",
            "group": "A",
            "model": "random_forest",
            "quartet": "lcc|c_avg|e_glob|h_pk",
            "macro_f1_mean": 0.99,
            "n_features_clean": 8,
            "in_sample": False,
        }
    )
    scores = pd.DataFrame(rows)
    control1 = pd.DataFrame(
        [
            {
                "N": 1500,
                "SNR": "inf",
                "group": "A",
                "view": "spectral_only",
                "model": model,
                "macro_f1_mean": 0.20,
                "n_features_clean": 4,
            }
            for model in ("random_forest", "logistic")
        ]
    )
    summary = summarize_quartet_scores(scores, control1, quartet_mode="sample_k30")
    rf = summary.loc[summary["model"] == "random_forest"].iloc[0]
    assert rf["n_quartets"] == 3
    assert abs(float(rf["topo4_median"]) - 0.50) < 1e-12
    assert abs(float(rf["canonical_macro_f1"]) - 0.99) < 1e-12
    assert abs(float(rf["gap_median"]) - 0.30) < 1e-12


def test_reproduction_lock_uses_half_up_rounding() -> None:
    recomputed = pd.DataFrame(
        [
            {
                "N": 1500,
                "SNR": "inf",
                "group": "Full",
                "view": "topological_only",
                "model": "random_forest",
                "macro_f1_mean": 0.9996,
            },
            {
                "N": 1500,
                "SNR": "inf",
                "group": "Full",
                "view": "spectral_only",
                "model": "random_forest",
                "macro_f1_mean": 0.9614,
            },
        ]
    )
    published = pd.DataFrame(
        [
            {
                "N": 1500,
                "SNR": "inf",
                "view": "topological_only",
                "model": "random_forest",
                "macro_f1_mean": 1.0004,
            },
            {
                "N": 1500,
                "SNR": "inf",
                "view": "spectral_only",
                "model": "random_forest",
                "macro_f1_mean": 0.9616,
            },
        ]
    )
    lock = reproduction_lock_table(recomputed, published)
    topo = lock.loc[lock["view"] == "topological_only"].iloc[0]
    spec = lock.loc[lock["view"] == "spectral_only"].iloc[0]
    assert bool(topo["match"]) is True
    assert topo["recomputed_rounded"] == "1.000"
    assert topo["published_rounded"] == "1.000"
    assert bool(spec["match"]) is False
    assert spec["published_rounded"] == "0.962"


def test_published_anchor_cell_rounds_to_the_manuscript() -> None:
    frame = load_published_phase_f1(PUBLISHED_F1)
    topo = frame.loc[
        (frame["N"] == 1500)
        & (frame["SNR"] == "inf")
        & (frame["view"] == "topological_only")
        & (frame["model"] == "random_forest"),
        "macro_f1_mean",
    ]
    spec = frame.loc[
        (frame["N"] == 1500)
        & (frame["SNR"] == "0")
        & (frame["view"] == "spectral_only")
        & (frame["model"] == "random_forest"),
        "macro_f1_mean",
    ]
    assert round_half_up(float(topo.iloc[0]), 3) == "1.000"
    assert round_half_up(float(spec.iloc[0]), 3) == "0.512"


def test_sanitization_does_not_use_labels_to_choose_columns() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "visibility__NVG__lcc": np.ones(20),
            "visibility__NVG__c_avg": rng.normal(size=20),
            "visibility__NVG__lambda2_g": rng.normal(size=20) + 0.2,
            "proximity__RN__c_avg": rng.normal(size=20),
        }
    )
    audit = AuditConfig(
        seed=42,
        n_folds=5,
        regimes=("a", "b"),
        variance_eps=1e-12,
        n_realizations=2,
    )
    labels_a = pd.Series(["a"] * 10 + ["b"] * 10, name="regime")
    labels_b = pd.Series(["b"] * 10 + ["a"] * 10, name="regime")
    cleaned_a = diagnose_and_clean(frame, audit)
    cleaned_b = diagnose_and_clean(frame, audit)
    assert cleaned_a.dropped_features == cleaned_b.dropped_features
    assert "visibility__NVG__lcc" in cleaned_a.dropped_features
    selected = select_columns(cleaned_a.x_clean.columns, ("NVG",), ("c_avg", "lambda2_g"))
    assert selected == ["visibility__NVG__c_avg", "visibility__NVG__lambda2_g"]
    assert select_columns(cleaned_a.x_clean.columns, ("NVG",), ("c_avg", "lambda2_g")) == select_columns(
        cleaned_b.x_clean.columns, ("NVG",), ("c_avg", "lambda2_g")
    )
    metrics = _evaluate_view(
        cleaned_a.x_clean.loc[:, selected],
        labels_a,
        view="topo",
        model_name="logistic",
        model=_make_models(audit.seed, rf_n_jobs=1)["logistic"],
        config=audit,
    )
    other = _evaluate_view(
        cleaned_b.x_clean.loc[:, selected],
        labels_b,
        view="topo",
        model_name="logistic",
        model=_make_models(audit.seed, rf_n_jobs=1)["logistic"],
        config=audit,
    )
    assert np.isfinite(metrics.macro_f1_mean)
    assert np.isfinite(other.macro_f1_mean)
    assert list(cleaned_a.x_clean.columns) == list(cleaned_b.x_clean.columns)
