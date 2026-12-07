"""Finite-sample nulls and an R=60 stability replica for BROJA PID (RQ2).

The primary cell stays at R=20. This module reads
``outputs/n1500_snr20_bundle`` and never writes into it. Permutations shuffle
the regime label only, on quantile codes frozen at the observed sample.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

from tsg.audit.artifacts import (
    atomic_write_json,
    atomic_write_text,
    load_features_npz,
    save_figure_trio,
    save_table_csv,
)
from tsg.audit.config import AuditConfig, apply_profile
from tsg.audit.features import all_feature_names, family_feature_mask, matrix_to_feature_row
from tsg.audit.health import diagnose_and_clean
from tsg.audit.information import (
    DYNAMIC_GROUPS,
    FAMILY_ORDER,
    FAMILY_SHORT,
    GAUSSIAN_RIDGE,
    first_principal_component,
    family_principal_scores,
)
from tsg.audit.o_information_bootstrap import (
    OmegaBootstrapConfig,
    apply_holm_correction,
    bootstrap_omega,
    bootstrap_report_from_features,
    holm_adjust,
)
from tsg.audit.pid_advanced import (
    AdvancedPIDConfig,
    adaptive_n_bins,
    empirical_joint_distribution,
    one_vs_rest_pid,
    pairwise_pid_advanced,
    quantile_bin_codes,
    rest_principal_score,
)
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_LABELS,
    REGIME_PUBLICATION_LABELS,
    REGIME_PUBLICATION_ORDER,
)
from tsg.descriptors.base import DESCRIPTOR_IDS

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = _REPO_ROOT / "outputs" / "n1500_snr20_bundle"
DEFAULT_OUTPUT = _REPO_ROOT / "outputs" / "reports" / "rq2_broja_controls"
DEFAULT_RQ3_CACHE = _REPO_ROOT / "outputs" / "reports" / "rq3_causal_controls" / "cache"
MANUSCRIPT_FIGURE = _REPO_ROOT / "paper" / "latex" / "figures" / "Figure_S12.pdf"

N_STEPS = 1500
SNR_DB = 20.0
MASTER_SEED = 42
PRIMARY_R = 20
STABILITY_R = 60
N_PERMUTATIONS = 500
DISCRETIZATION_SEED = 0
PERMUTATION_BASE_SEED = 91_337_421
LOCK_ATOL_BITS = 1e-3
ATOM_NAMES: tuple[str, ...] = (
    "mi_joint",
    "redundancy",
    "unique_i",
    "unique_j",
    "synergy",
)
GROUP_ORDER: tuple[str, ...] = (
    "stochastic",
    "chaotic_flows",
    "discrete_maps",
    "structured_other",
)
GROUP_LABELS_EN: dict[str, str] = {
    "stochastic": "Stochastic",
    "chaotic_flows": "Chaotic flows",
    "discrete_maps": "Discrete maps",
    "structured_other": "Structured",
}
RQ3_REUSED_REGIMES: tuple[str, ...] = (
    "white_noise",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic",
)
REGIMES_TO_EXTRACT: tuple[str, ...] = (
    "fbm_antipersistent",
    "brownian",
    "fbm_persistent",
    "logistic_weak",
    "regime_switching",
)
# Published Table S5 Panel C, three decimals, R=20. The replica does not refit them.
PUBLISHED_OMEGA_R20: tuple[dict[str, Any], ...] = (
    {"mode": "A", "scope": "global", "group": "global", "n": 240, "omega": 0.459, "p_holm": 0.017},
    {"mode": "A", "scope": "group", "group": "stochastic", "n": 100, "omega": 2.065, "p_holm": 0.017},
    {"mode": "A", "scope": "group", "group": "chaotic_flows", "n": 40, "omega": 0.001, "p_holm": 1.000},
    {"mode": "A", "scope": "group", "group": "discrete_maps", "n": 60, "omega": 0.139, "p_holm": 0.017},
    {"mode": "A", "scope": "group", "group": "structured_other", "n": 40, "omega": 0.001, "p_holm": 1.000},
    {"mode": "B", "scope": "group", "group": "stochastic", "n": 100, "omega": 1.138, "p_holm": 0.004},
    {"mode": "B", "scope": "group", "group": "chaotic_flows", "n": 40, "omega": 0.812, "p_holm": 0.004},
    {"mode": "B", "scope": "group", "group": "discrete_maps", "n": 60, "omega": 1.691, "p_holm": 0.004},
    {"mode": "B", "scope": "group", "group": "structured_other", "n": 40, "omega": 0.270, "p_holm": 0.004},
)
FOCUS_REGIMES: tuple[str, ...] = ("fbm_antipersistent", "fbm_persistent", "rossler")


@dataclass
class RQ2ControlConfig:
    """Paths and Monte Carlo sizes for the RQ2 BROJA controls.

    ``discretization_seed`` is the published BROJA seed (CLI default 0).
    Permutation streams use ``permutation_base_seed`` and do not reuse 42.
    """

    bundle_dir: Path = DEFAULT_BUNDLE
    output_dir: Path = DEFAULT_OUTPUT
    rq3_cache_dir: Path = DEFAULT_RQ3_CACHE
    n_permutations: int = N_PERMUTATIONS
    n_workers: int = 3
    primary_r: int = PRIMARY_R
    stability_r: int = STABILITY_R
    discretization_seed: int = DISCRETIZATION_SEED
    permutation_base_seed: int = PERMUTATION_BASE_SEED
    lock_atol_bits: float = LOCK_ATOL_BITS
    overwrite_cache: bool = False
    manuscript_figure: Path = MANUSCRIPT_FIGURE

    def __post_init__(self) -> None:
        self.bundle_dir = Path(self.bundle_dir)
        self.output_dir = Path(self.output_dir)
        self.rq3_cache_dir = Path(self.rq3_cache_dir)
        self.manuscript_figure = Path(self.manuscript_figure)


@dataclass
class SolverRecord:
    """One BROJA call, including the ECOS metadata dit's PID wrapper drops."""

    redundancy: float
    unique_i: float
    unique_j: float
    synergy: float
    mi_i: float
    mi_j: float
    mi_joint: float
    n_outcomes: int
    method: str
    converged: bool
    guard: str
    primal_infeas: float
    dual_infeas: float
    note: str = ""

    def as_atoms(self) -> dict[str, float]:
        return {
            "mi_joint": self.mi_joint,
            "redundancy": self.redundancy,
            "unique_i": self.unique_i,
            "unique_j": self.unique_j,
            "synergy": self.synergy,
        }


def plug_in_synergy_bias_bits(
    n_samples: int,
    *,
    n_joint_states: int = 9,
    n_marginal_states: int = 3,
    n_classes: int = 2,
) -> float:
    """Miller–Madow excess of joint MI over the two marginal MIs, in bits.

    A ``9 x 2`` table has 8 joint degrees of freedom against the label and
    each 3-bin marginal has 2. The difference, ``(8 - 2 - 2) / (2 n ln 2)``,
    is the plug-in mass that the null tends to park in synergy. At ``n=40``
    this is about 0.072 bits.
    """
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    joint_df = int(n_joint_states) - 1
    marginal_df = int(n_marginal_states) - 1
    class_df = int(n_classes) - 1
    excess_df = joint_df - 2 * marginal_df
    return float(excess_df * class_df / (2.0 * n_samples * np.log(2.0)))


def right_tailed_pvalue(observed: float, null: NDArray[np.floating]) -> float:
    """``(1 + #{null >= observed}) / (n_finite + 1)``."""
    values = np.asarray(null, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0 or not np.isfinite(observed):
        return float("nan")
    n_ge = int(np.sum(finite >= float(observed)))
    return float(n_ge + 1) / float(finite.size + 1)


def synergy_fraction(synergy: float, joint: float) -> float:
    """``S/I`` when ``I > 0``; NaN when the joint information is zero."""
    if not np.isfinite(joint) or not np.isfinite(synergy) or joint <= 0.0:
        return float("nan")
    return float(synergy / joint)


def _limit_blas_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, "1")


def _clip_atom(value: float) -> float:
    if abs(value) < 1e-10:
        return 0.0
    return float(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return str(value)


def permutation_seed(base_seed: int, replica_index: int, task_index: int) -> int:
    """Independent PCG stream. It does not reuse the generator seed 42."""
    return int(base_seed + 100_003 * int(replica_index) + int(task_index))


def solve_broja(
    codes_i: NDArray[np.integer],
    codes_j: NDArray[np.integer],
    labels: NDArray[np.str_],
) -> SolverRecord:
    """BROJA atoms plus the solver record ``PID_BROJA`` does not keep.

    Unique informations come from ``broja_solve_bivariate`` (the same cone
    program ``method='auto'`` selects). Redundancy and synergy then follow
    from the chain rule identities, which match ``PID_BROJA.get_pi`` to
    solver tolerance. Atoms inside ``1e-10`` are clipped, as in the
    published pipeline.
    """
    from dit.algorithms.broja_method import broja_solve_bivariate

    dist = empirical_joint_distribution(codes_i, codes_j, labels)
    n_outcomes = int(len(dist.outcomes))
    note = ""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mi_i = float(dist.mutual_information(["Si"], ["Y"]))
            mi_j = float(dist.mutual_information(["Sj"], ["Y"]))
            mi_joint = float(dist.mutual_information(["Si", "Sj"], ["Y"]))
            uniques, meta = broja_solve_bivariate(
                dist, (("Si",), ("Sj",)), ("Y",), method="auto"
            )
            for item in caught:
                note = f"{item.category.__name__}: {item.message}"
    except Exception as exc:
        nan = float("nan")
        return SolverRecord(
            redundancy=nan,
            unique_i=nan,
            unique_j=nan,
            synergy=nan,
            mi_i=nan,
            mi_j=nan,
            mi_joint=nan,
            n_outcomes=n_outcomes,
            method="failed",
            converged=False,
            guard="exception",
            primal_infeas=float("nan"),
            dual_infeas=float("nan"),
            note=f"{type(exc).__name__}: {exc}",
        )
    unique_i = _clip_atom(float(uniques[("Si",)]))
    unique_j = _clip_atom(float(uniques[("Sj",)]))
    redundancy = _clip_atom(mi_i - float(uniques[("Si",)]))
    synergy = _clip_atom(mi_joint - redundancy - unique_i - unique_j)
    return SolverRecord(
        redundancy=redundancy,
        unique_i=unique_i,
        unique_j=unique_j,
        synergy=synergy,
        mi_i=float(mi_i),
        mi_j=float(mi_j),
        mi_joint=float(mi_joint),
        n_outcomes=n_outcomes,
        method=str(meta.get("method", "")),
        converged=bool(meta.get("converged", False)),
        guard=str(meta.get("guard", "")),
        primal_infeas=float(meta.get("primal_infeas", np.nan)),
        dual_infeas=float(meta.get("dual_infeas", np.nan)),
        note=note,
    )


def _solver_is_clean(record: SolverRecord) -> bool:
    return (
        record.method == "cone"
        and record.converged
        and record.guard == "ok"
        and record.note == ""
        and np.isfinite(record.mi_joint)
    )


def _pid_config() -> AdvancedPIDConfig:
    return AdvancedPIDConfig(
        estimator="broja",
        n_bins=3,
        max_bins=4,
        seed=DISCRETIZATION_SEED,
        clip_neg_atoms=True,
    )


def reproduction_lock(
    features: pd.DataFrame,
    labels: pd.Series,
    published_pairs: pd.DataFrame,
    published_rest: pd.DataFrame,
    *,
    atol: float = LOCK_ATOL_BITS,
) -> pd.DataFrame:
    """Recompute the 34 published BROJA rows and compare them to Table S4.

    Raises
    ------
    RuntimeError
        If any atom differs from the published CSV by more than ``atol`` bits.
    """
    config = _pid_config()
    scores = family_principal_scores(features)
    pair_atoms = pairwise_pid_advanced(features, labels, config=config, scores=scores)
    rest_atoms = one_vs_rest_pid(
        features,
        labels,
        config=config,
        scores=scores,
        estimators=("broja",),
    )
    rows: list[dict[str, Any]] = []
    pair_pub = published_pairs[published_pairs["estimator"].astype(str) == "broja"]
    for atom in pair_atoms:
        if atom.estimator != "broja":
            continue
        match = pair_pub[
            (pair_pub["scope"].astype(str) == atom.scope)
            & (pair_pub["group"].fillna("").astype(str) == (atom.group or ""))
            & (pair_pub["family_i"].astype(str) == atom.family_i)
            & (pair_pub["family_j"].astype(str) == atom.family_j)
        ]
        if len(match) != 1:
            raise RuntimeError(
                f"Published pairwise row missing for {atom.scope}/{atom.group}/"
                f"{atom.family_i}/{atom.family_j} (found {len(match)})"
            )
        published = match.iloc[0]
        for column in ("redundancy", "unique_i", "unique_j", "synergy", "mi_joint"):
            rows.append(
                {
                    "kind": "pair",
                    "scope": atom.scope,
                    "group": atom.group,
                    "family_i": atom.family_i,
                    "family_j": atom.family_j,
                    "atom": column,
                    "recomputed": float(getattr(atom, column)),
                    "published": float(published[column]),
                }
            )
    rest_pub = published_rest[published_rest["estimator"].astype(str) == "broja"]
    rest_map = {
        "redundancy": "redundancy",
        "unique_i": "unique_family",
        "unique_j": "unique_rest",
        "synergy": "synergy",
        "mi_joint": "mi_joint",
    }
    for atom in rest_atoms:
        match = rest_pub[rest_pub["family"].astype(str) == atom.family]
        if len(match) != 1:
            raise RuntimeError(f"Published one-versus-rest row missing for {atom.family}")
        published = match.iloc[0]
        for column, source in rest_map.items():
            if column == "unique_i":
                observed = float(atom.unique_family)
            elif column == "unique_j":
                observed = float(atom.unique_rest)
            else:
                observed = float(getattr(atom, column))
            rows.append(
                {
                    "kind": "one_vs_rest",
                    "scope": "one_vs_rest",
                    "group": "",
                    "family_i": atom.family,
                    "family_j": "rest",
                    "atom": column,
                    "recomputed": observed,
                    "published": float(published[source]),
                }
            )
    frame = pd.DataFrame(rows)
    frame["abs_error"] = (frame["recomputed"] - frame["published"]).abs()
    worst = float(frame["abs_error"].max()) if not frame.empty else 0.0
    logger.info("Reproduction lock: %d atoms, max |error|=%.3e bits", len(frame), worst)
    if worst > float(atol):
        offender = frame.loc[frame["abs_error"].idxmax()]
        raise RuntimeError(
            "Table S4 reproduction lock failed: "
            f"max |error|={worst:.3e} bits on {offender['kind']} "
            f"{offender['family_i']}|{offender['family_j']} {offender['atom']} "
            f"(atol={atol})"
        )
    if len(pair_atoms) != 30 or len(rest_atoms) != 4:
        raise RuntimeError(
            f"Expected 30 pairwise and 4 one-versus-rest BROJA rows, "
            f"found {len(pair_atoms)} and {len(rest_atoms)}"
        )
    return frame


def _default_scopes(labels: pd.Series) -> dict[str, tuple[str, ...]]:
    scopes: dict[str, tuple[str, ...]] = {
        "global": tuple(sorted(set(labels.astype(str))))
    }
    for name, members in DYNAMIC_GROUPS.items():
        scopes[name] = members
    return scopes


def build_frozen_tasks(
    scores: pd.DataFrame,
    labels: pd.Series,
    *,
    replica: str,
    replica_index: int,
    config: RQ2ControlConfig,
) -> list[dict[str, Any]]:
    """Quantile codes for the 34 BROJA rows, in the published pair-seed order."""
    pid = _pid_config()
    tasks: list[dict[str, Any]] = []
    pair_index = 0
    label_values = labels.astype(str)
    for scope_name, members in _default_scopes(label_values).items():
        mask = label_values.isin(set(members)).to_numpy()
        n = int(mask.sum())
        if n < pid.min_samples:
            logger.warning("Skipping scope %s (n=%d)", scope_name, n)
            continue
        y_scope = label_values.to_numpy()[mask]
        n_classes = int(len(np.unique(y_scope)))
        block = "global" if scope_name == "global" else scope_name
        scope = "global" if scope_name == "global" else "group"
        group = "" if scope_name == "global" else scope_name
        for left, right in combinations(FAMILY_ORDER, 2):
            pair_index += 1
            pair_seed = pair_index * 101
            n_bins = adaptive_n_bins(n, pid.n_bins, n_classes, max_bins=pid.max_bins)
            codes_i = quantile_bin_codes(
                scores.loc[mask, left].to_numpy(dtype=float),
                n_bins,
                seed=pid.seed + pair_seed,
            )
            codes_j = quantile_bin_codes(
                scores.loc[mask, right].to_numpy(dtype=float),
                n_bins,
                seed=pid.seed + pair_seed + 17,
            )
            tasks.append(
                _task_payload(
                    replica=replica,
                    replica_index=replica_index,
                    task_index=len(tasks),
                    scope=scope,
                    group=group,
                    block=block,
                    family_i=left,
                    family_j=right,
                    kind="pair",
                    codes_i=codes_i,
                    codes_j=codes_j,
                    labels=y_scope.astype(str),
                    n_bins=n_bins,
                    config=config,
                )
            )
    for fam_idx, family in enumerate(FAMILY_ORDER):
        rest = rest_principal_score(scores, family)
        y_all = label_values.to_numpy()
        n_bins = adaptive_n_bins(
            int(len(y_all)),
            pid.n_bins,
            int(len(np.unique(y_all))),
            max_bins=pid.max_bins,
        )
        pair_seed = 1000 + fam_idx * 50
        codes_i = quantile_bin_codes(
            scores[family].to_numpy(dtype=float),
            n_bins,
            seed=pid.seed + pair_seed,
        )
        codes_j = quantile_bin_codes(rest, n_bins, seed=pid.seed + pair_seed + 17)
        tasks.append(
            _task_payload(
                replica=replica,
                replica_index=replica_index,
                task_index=len(tasks),
                scope="one_vs_rest",
                group="",
                block="one_vs_rest",
                family_i=family,
                family_j="rest",
                kind="one_vs_rest",
                codes_i=codes_i,
                codes_j=codes_j,
                labels=y_all.astype(str),
                n_bins=n_bins,
                config=config,
            )
        )
    return tasks


def _task_payload(
    *,
    replica: str,
    replica_index: int,
    task_index: int,
    scope: str,
    group: str,
    block: str,
    family_i: str,
    family_j: str,
    kind: str,
    codes_i: NDArray[np.integer],
    codes_j: NDArray[np.integer],
    labels: NDArray[np.str_],
    n_bins: int,
    config: RQ2ControlConfig,
) -> dict[str, Any]:
    pair = (
        f"{FAMILY_SHORT[family_i]} | rest"
        if family_j == "rest"
        else f"{FAMILY_SHORT[family_i]} | {FAMILY_SHORT[family_j]}"
    )
    return {
        "task_id": f"{replica}|{scope}|{group}|{family_i}|{family_j}",
        "replica": replica,
        "replica_index": int(replica_index),
        "task_index": int(task_index),
        "scope": scope,
        "group": group,
        "block": block,
        "family_i": family_i,
        "family_j": family_j,
        "kind": kind,
        "pair_label": pair,
        "codes_i": np.asarray(codes_i, dtype=int),
        "codes_j": np.asarray(codes_j, dtype=int),
        "labels": np.asarray(labels, dtype=str),
        "n_bins": int(n_bins),
        "n_samples": int(len(labels)),
        "n_permutations": int(config.n_permutations),
        "seed": permutation_seed(config.permutation_base_seed, replica_index, task_index),
    }


def _permutation_task(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Observed BROJA row plus ``B`` label shuffles on frozen quantile codes."""
    _limit_blas_threads()
    codes_i = np.asarray(payload["codes_i"], dtype=int)
    codes_j = np.asarray(payload["codes_j"], dtype=int)
    labels = np.asarray(payload["labels"], dtype=str)
    n_perm = int(payload["n_permutations"])
    rng = np.random.default_rng(int(payload["seed"]))
    observed = solve_broja(codes_i, codes_j, labels)
    null = {name: np.empty(n_perm, dtype=float) for name in ATOM_NAMES}
    notes: list[str] = []
    n_failures = 0
    n_not_cone = 0
    n_not_converged = 0
    n_guard_lifted = 0
    max_primal = 0.0
    max_dual = 0.0
    if not _solver_is_clean(observed):
        notes.append(f"observed: {observed.method}/{observed.guard}/{observed.note}")
    if np.isfinite(observed.primal_infeas):
        max_primal = float(observed.primal_infeas)
    if np.isfinite(observed.dual_infeas):
        max_dual = float(observed.dual_infeas)
    for draw in range(n_perm):
        shuffled = labels[rng.permutation(labels.size)]
        record = solve_broja(codes_i, codes_j, shuffled)
        atoms = record.as_atoms()
        for name in ATOM_NAMES:
            null[name][draw] = atoms[name]
        if not np.isfinite(record.mi_joint) or record.method == "failed":
            n_failures += 1
            if len(notes) < 12:
                notes.append(record.note or "non-finite joint information")
        if record.method != "cone":
            n_not_cone += 1
        if not record.converged:
            n_not_converged += 1
        if record.guard not in {"ok", ""}:
            n_guard_lifted += 1
        if np.isfinite(record.primal_infeas):
            max_primal = max(max_primal, float(record.primal_infeas))
        if np.isfinite(record.dual_infeas):
            max_dual = max(max_dual, float(record.dual_infeas))
        if record.note and len(notes) < 12:
            notes.append(record.note)
    return {
        "task_id": payload["task_id"],
        "replica": payload["replica"],
        "scope": payload["scope"],
        "group": payload["group"],
        "block": payload["block"],
        "family_i": payload["family_i"],
        "family_j": payload["family_j"],
        "pair_label": payload["pair_label"],
        "kind": payload["kind"],
        "n_bins": int(payload["n_bins"]),
        "n_samples": int(payload["n_samples"]),
        "n_outcomes": int(observed.n_outcomes),
        "observed": observed.as_atoms(),
        "null": null,
        "n_failures": n_failures,
        "n_not_cone": n_not_cone,
        "n_not_converged": n_not_converged,
        "n_guard_lifted": n_guard_lifted,
        "max_primal_infeas": max_primal,
        "max_dual_infeas": max_dual,
        "notes": notes,
        "observed_method": observed.method,
        "observed_guard": observed.guard,
        "observed_converged": observed.converged,
    }


def _null_summaries(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Atom-wise null mean, q95, excess and right-tailed p-value."""
    rows: list[dict[str, Any]] = []
    observed: Mapping[str, float] = result["observed"]
    null: Mapping[str, NDArray[np.floating]] = result["null"]
    joint_null = np.asarray(null["mi_joint"], dtype=float)
    synergy_null = np.asarray(null["synergy"], dtype=float)
    derived: dict[str, NDArray[np.floating]] = {
        name: np.asarray(null[name], dtype=float) for name in ATOM_NAMES
    }
    if result["scope"] == "group":
        ratio = np.full(joint_null.shape, np.nan, dtype=float)
        positive = np.isfinite(joint_null) & (joint_null > 0.0)
        ratio[positive] = synergy_null[positive] / joint_null[positive]
        derived["synergy_fraction"] = ratio
    if result["scope"] == "global":
        derived["unique_min"] = np.minimum(
            np.asarray(null["unique_i"], dtype=float),
            np.asarray(null["unique_j"], dtype=float),
        )
    observed_derived = dict(observed)
    if result["scope"] == "group":
        observed_derived["synergy_fraction"] = synergy_fraction(
            float(observed["synergy"]), float(observed["mi_joint"])
        )
    if result["scope"] == "global":
        observed_derived["unique_min"] = float(
            min(float(observed["unique_i"]), float(observed["unique_j"]))
        )
    for atom, samples in derived.items():
        finite = samples[np.isfinite(samples)]
        obs = float(observed_derived[atom])
        mean = float(np.mean(finite)) if finite.size else float("nan")
        q95 = float(np.quantile(finite, 0.95)) if finite.size else float("nan")
        rows.append(
            {
                "task_id": result["task_id"],
                "replica": result["replica"],
                "scope": result["scope"],
                "group": result["group"],
                "block": result["block"],
                "family_i": result["family_i"],
                "family_j": result["family_j"],
                "pair_label": result["pair_label"],
                "kind": result["kind"],
                "n_samples": int(result["n_samples"]),
                "n_bins": int(result["n_bins"]),
                "n_outcomes": int(result["n_outcomes"]),
                "atom": atom,
                "a_obs": obs,
                "a_null_mean": mean,
                "a_null_q95": q95,
                "delta": obs - mean if np.isfinite(obs) and np.isfinite(mean) else float("nan"),
                "p_right": right_tailed_pvalue(obs, samples),
                "n_finite": int(finite.size),
                "n_failures": int(result["n_failures"]),
                "n_permutations": int(samples.size),
            }
        )
    return rows


def apply_block_holm(frame: pd.DataFrame) -> pd.DataFrame:
    """Holm–Bonferroni inside each (replica, block, atom) family of rows."""
    out = frame.copy()
    out["p_holm"] = np.nan
    for (_, _, _), index in out.groupby(["replica", "block", "atom"], sort=False).groups.items():
        positions = list(index)
        adjusted = holm_adjust([float(out.at[pos, "p_right"]) for pos in positions])
        for pos, value in zip(positions, adjusted):
            out.at[pos, "p_holm"] = value
    return out


def _passes_atom(row: pd.Series) -> bool:
    return bool(
        np.isfinite(row["a_obs"])
        and np.isfinite(row["a_null_q95"])
        and np.isfinite(row["p_holm"])
        and float(row["a_obs"]) > float(row["a_null_q95"])
        and float(row["p_holm"]) < 0.05
    )


def synergy_decisions(summary: pd.DataFrame) -> list[dict[str, Any]]:
    """Whether ``I`` and ``S`` both clear q95 and Holm, at R=20 and at R=60.

    ``S/I`` is stored for the table. It is not the editorial criterion.
    """
    focus = summary[
        summary["group"].isin(["chaotic_flows", "structured_other"])
        & summary["atom"].isin(["mi_joint", "synergy", "synergy_fraction"])
    ]
    decisions: list[dict[str, Any]] = []
    keys = focus.groupby(["group", "family_i", "family_j", "pair_label"], sort=False).groups
    for (group, family_i, family_j, pair_label) in keys:
        entry: dict[str, Any] = {
            "group": str(group),
            "family_i": str(family_i),
            "family_j": str(family_j),
            "pair_label": str(pair_label),
        }
        both = True
        for replica in ("R20", "R60"):
            block = focus[
                (focus["group"] == group)
                & (focus["family_i"] == family_i)
                & (focus["family_j"] == family_j)
                & (focus["replica"] == replica)
            ]
            sliced = {str(row["atom"]): row for _, row in block.iterrows()}
            joint = sliced.get("mi_joint")
            synergy = sliced.get("synergy")
            fraction = sliced.get("synergy_fraction")
            passes = False
            if joint is not None and synergy is not None:
                passes = _passes_atom(joint) and _passes_atom(synergy)
            both = both and passes
            entry[replica] = {
                "I_obs": None if joint is None else float(joint["a_obs"]),
                "I_null_mean": None if joint is None else float(joint["a_null_mean"]),
                "I_q95": None if joint is None else float(joint["a_null_q95"]),
                "I_p_right": None if joint is None else float(joint["p_right"]),
                "I_p_holm": None if joint is None else float(joint["p_holm"]),
                "S_obs": None if synergy is None else float(synergy["a_obs"]),
                "S_null_mean": None if synergy is None else float(synergy["a_null_mean"]),
                "S_q95": None if synergy is None else float(synergy["a_null_q95"]),
                "S_p_right": None if synergy is None else float(synergy["p_right"]),
                "S_p_holm": None if synergy is None else float(synergy["p_holm"]),
                "S_over_I": None if fraction is None else float(fraction["a_obs"]),
                "passes_I_and_S": passes,
            }
        entry["survives_both"] = bool(both)
        decisions.append(entry)
    return decisions


def _extract_job(
    dataset_id: str,
    realization: int,
    cache_dir: str,
    *,
    overwrite: bool,
) -> str:
    """One original series at N=1500, SNR=20 dB, written only under ``cache_dir``."""
    _limit_blas_threads()
    path = Path(cache_dir) / f"{dataset_id}__r{int(realization):04d}.npz"
    if path.exists() and not overwrite:
        return str(path)
    from tsg.audit.ensemble import generate_one_matrix, realization_seed
    from tsg.audit.hard_frontiers_difficulty import _SnrTransform, difficulty_noise_seed
    from tsg.audit.ensemble import load_generator_suite_config
    from tsg.descriptors.config import DescriptorConfig

    audit = apply_profile(
        AuditConfig.from_yaml(_REPO_ROOT / "configs" / "phase2_hard_frontiers.yaml"),
        "paper",
    )
    from dataclasses import replace

    audit = replace(audit, n_steps=N_STEPS, seed=MASTER_SEED)
    seed = realization_seed(MASTER_SEED, dataset_id, int(realization))
    noise_seed = difficulty_noise_seed(
        MASTER_SEED, dataset_id, int(realization), N_STEPS, SNR_DB
    )
    record = generate_one_matrix(
        dataset_id,
        seed=seed,
        audit_config=audit,
        generator_config=load_generator_suite_config(),
        descriptor_config=DescriptorConfig(),
        values_transform=_SnrTransform(SNR_DB, noise_seed),
    )
    names = all_feature_names(audit.methods, DESCRIPTOR_IDS)
    row = matrix_to_feature_row(record["matrix"], methods=audit.methods)
    vector = np.asarray([row[name] for name in names], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dataset_id=np.asarray(dataset_id),
        realization=np.asarray(int(realization)),
        feature_names=np.asarray(names, dtype=object),
        features=vector,
    )
    return str(path)


def _load_extracted_row(path: Path, columns: Sequence[str]) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        names = [str(item) for item in data["feature_names"].tolist()]
        values = np.asarray(data["features"], dtype=float)
        dataset_id = str(data["dataset_id"])
        realization = int(data["realization"])
    by_name = dict(zip(names, values))
    row = {column: float(by_name[column]) for column in columns}
    row["regime"] = dataset_id
    row["realization"] = realization
    return row


def _load_rq3_original(
    cache_dir: Path,
    dataset_id: str,
    realization: int,
    columns: Sequence[str],
) -> dict[str, Any]:
    from tsg.audit.rq3_causal_controls import paper_surrogate_config

    path = cache_dir / f"{dataset_id}__r{int(realization):04d}__original.npz"
    methods = paper_surrogate_config(n_realizations=PRIMARY_R).audit.methods
    surrogate_names = all_feature_names(methods, DESCRIPTOR_IDS)
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["features"], dtype=float)
    if values.shape != (len(surrogate_names),):
        raise RuntimeError(
            f"Unexpected RQ3 feature width in {path.name}: {values.shape}"
        )
    by_name = dict(zip(surrogate_names, values))
    missing = [column for column in columns if column not in by_name]
    if missing:
        raise RuntimeError(f"RQ3 cache {path.name} lacks columns {missing[:4]}")
    row = {column: float(by_name[column]) for column in columns}
    row["regime"] = str(dataset_id)
    row["realization"] = int(realization)
    return row


def assemble_r60_panel(config: RQ2ControlConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """R=0..19 from the bundle, seven regimes from the RQ3 cache, five extracted.

    The analysis columns are the R=20 active set. A column of that set that is
    non-finite or below the variance floor at R=60 is dropped and recorded.
    Columns that would pass only at R=60 are not added.
    """
    raw_path = (
        config.bundle_dir / "reports" / "phase2_information" / "data" / "features_raw.npz"
    )
    clean_path = (
        config.bundle_dir / "reports" / "phase2_information" / "data" / "features_clean.npz"
    )
    raw_payload = load_features_npz(raw_path)
    clean_payload = load_features_npz(clean_path)
    columns = list(raw_payload["feature_names"])
    primary = pd.DataFrame(raw_payload["X"], columns=columns)
    primary["regime"] = raw_payload["y"]
    primary["realization"] = np.asarray(raw_payload["realization_ids"], dtype=int)
    if int(primary["realization"].max()) > config.primary_r - 1:
        raise RuntimeError("Primary raw panel contains realizations beyond R=20")

    extra_rows: list[dict[str, Any]] = []
    for regime in RQ3_REUSED_REGIMES:
        for realization in range(config.primary_r, config.stability_r):
            extra_rows.append(
                _load_rq3_original(config.rq3_cache_dir, regime, realization, columns)
            )

    cache_dir = config.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (regime, realization)
        for regime in REGIMES_TO_EXTRACT
        for realization in range(config.primary_r, config.stability_r)
        if config.overwrite_cache
        or not (cache_dir / f"{regime}__r{realization:04d}.npz").exists()
    ]
    logger.info("Extracting %d missing R=60 series with %d workers", len(jobs), config.n_workers)
    if jobs:
        Parallel(n_jobs=config.n_workers)(
            delayed(_extract_job)(
                regime,
                realization,
                str(cache_dir),
                overwrite=config.overwrite_cache,
            )
            for regime, realization in jobs
        )
    for regime in REGIMES_TO_EXTRACT:
        for realization in range(config.primary_r, config.stability_r):
            extra_rows.append(
                _load_extracted_row(cache_dir / f"{regime}__r{realization:04d}.npz", columns)
            )
    extra = pd.DataFrame(extra_rows)
    panel = pd.concat([primary, extra], ignore_index=True)
    order = {name: index for index, name in enumerate(REGIME_PUBLICATION_ORDER)}
    panel["_order"] = panel["regime"].map(order)
    panel = panel.sort_values(["_order", "realization"], kind="mergesort").drop(columns="_order")
    panel = panel.reset_index(drop=True)
    expected = 12 * int(config.stability_r)
    if len(panel) != expected:
        raise RuntimeError(f"R=60 panel has {len(panel)} rows, expected {expected}")

    r20_columns = list(clean_payload["feature_names"])
    audit = apply_profile(
        AuditConfig.from_yaml(_REPO_ROOT / "configs" / "phase2_hard_frontiers.yaml"),
        "paper",
    )
    restricted = panel.loc[:, r20_columns]
    screened = diagnose_and_clean(restricted, audit)
    kept = list(screened.x_clean.columns)
    full_screen = diagnose_and_clean(panel.loc[:, columns], audit)
    would_add = sorted(set(full_screen.x_clean.columns) - set(r20_columns))
    report = {
        "n_rows": int(len(panel)),
        "n_raw_columns": int(len(columns)),
        "n_r20_active": int(len(r20_columns)),
        "n_kept": int(len(kept)),
        "dropped_from_r20_set": screened.dropped_features,
        "drop_reasons": screened.drop_reasons,
        "columns_that_would_pass_only_at_r60": would_add,
        "kept_columns": kept,
    }
    logger.info(
        "R=60 sanitizer kept %d of %d R=20 columns; %d extra columns would pass and are unused",
        len(kept),
        len(r20_columns),
        len(would_add),
    )
    clean = panel.loc[:, kept].copy()
    clean.insert(0, "realization", panel["realization"].to_numpy())
    clean.insert(0, "regime", panel["regime"].to_numpy())
    stored = panel.loc[:, columns].copy()
    stored.insert(0, "realization", panel["realization"].to_numpy())
    stored.insert(0, "regime", panel["regime"].to_numpy())
    return stored, clean, report


def _feature_matrix(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    labels = clean["regime"].astype(str)
    features = clean.drop(columns=["regime", "realization"])
    return features, labels.reset_index(drop=True)


def local_family_scores(features: pd.DataFrame, mask: NDArray[np.bool_]) -> pd.DataFrame:
    """Refit each family PC1 on the rows selected by ``mask`` (Omega Mode B)."""
    block = features.loc[mask]
    scores: dict[str, NDArray[np.floating]] = {}
    for family in FAMILY_ORDER:
        columns = family_feature_mask(block.columns, family)
        values = block.loc[:, columns].to_numpy(dtype=float)
        scores[family] = first_principal_component(values)
    return pd.DataFrame(scores, index=block.index)


def _covariance_flags(samples: NDArray[np.floating]) -> dict[str, bool]:
    data = np.asarray(samples, dtype=float)
    n_samples, n_dim = data.shape
    centered = data - data.mean(axis=0, keepdims=True)
    degrees = n_samples - 1
    covariance = (centered.T @ centered) / float(degrees)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    scale = max(float(np.mean(np.clip(eigenvalues, 0.0, None))), 1e-12)
    well_conditioned = bool(float(eigenvalues.min()) > 1e-10 * scale)
    wishart_ok = bool(degrees - (n_dim - 1) >= 2)
    return {
        "ridge_used": not well_conditioned,
        "wishart_used": bool(well_conditioned and wishart_ok),
    }


def omega_r60_report(
    features: pd.DataFrame,
    labels: pd.Series,
) -> pd.DataFrame:
    """Mode A (m=17 Holm) and Mode B (m=4 Holm) at R=60, B=1000, seed 0."""
    config = OmegaBootstrapConfig(
        n_bootstrap=1000,
        n_permutations=1000,
        seed=0,
        ridge=GAUSSIAN_RIDGE,
    )
    mode_a, scores = bootstrap_report_from_features(
        features,
        labels,
        config=config,
        regimes=tuple(sorted(REGIME_PUBLICATION_ORDER)),
        scores=None,
    )
    rows: list[dict[str, Any]] = []
    for item in mode_a:
        if item.scope == "global":
            matrix = scores.to_numpy(dtype=float)
            group = "global"
        elif item.scope == "group":
            mask = labels.isin(DYNAMIC_GROUPS[item.group]).to_numpy()
            matrix = scores.to_numpy(dtype=float)[mask]
            group = item.group
        else:
            mask = labels.to_numpy() == item.group
            matrix = scores.to_numpy(dtype=float)[mask]
            group = item.group
        flags = _covariance_flags(matrix)
        rows.append(
            {
                "mode": "A",
                "scope": item.scope,
                "group": group,
                "n_samples": int(item.n_samples),
                "omega": float(item.omega_bits),
                "ci_low": float(item.ci_low),
                "ci_high": float(item.ci_high),
                "p_perm": float(item.p_perm),
                "p_holm": float(item.p_holm),
                "wishart_used": bool(flags["wishart_used"]),
                "ridge_used": bool(flags["ridge_used"]),
            }
        )
    local_results = []
    for offset, group_name in enumerate(GROUP_ORDER, start=1):
        mask = labels.isin(DYNAMIC_GROUPS[group_name]).to_numpy()
        local = local_family_scores(features, mask)
        omega, lo, hi, _p_boot, p_perm, _reps = bootstrap_omega(
            local.to_numpy(dtype=float), config, seed_offset=1000 * offset
        )
        from tsg.audit.o_information_bootstrap import _pack_result

        local_results.append(
            _pack_result(
                scope="group",
                group=group_name,
                omega=omega,
                n_samples=int(mask.sum()),
                config=config,
                ci_low=lo,
                ci_high=hi,
                p_value=_p_boot,
                p_perm=p_perm,
                replicates=_reps,
            )
        )
    for item in apply_holm_correction(local_results):
        mask = labels.isin(DYNAMIC_GROUPS[item.group]).to_numpy()
        flags = _covariance_flags(local_family_scores(features, mask).to_numpy(dtype=float))
        rows.append(
            {
                "mode": "B",
                "scope": "group",
                "group": item.group,
                "n_samples": int(item.n_samples),
                "omega": float(item.omega_bits),
                "ci_low": float(item.ci_low),
                "ci_high": float(item.ci_high),
                "p_perm": float(item.p_perm),
                "p_holm": float(item.p_holm),
                "wishart_used": bool(flags["wishart_used"]),
                "ridge_used": bool(flags["ridge_used"]),
            }
        )
    return pd.DataFrame(rows)


def product_rest_codes(scores: pd.DataFrame, family: str, *, seed: int) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """3-bin family code and the 27-state product of the other three PC1s."""
    others = [name for name in FAMILY_ORDER if name != family]
    parts = [
        quantile_bin_codes(scores[name].to_numpy(dtype=float), 3, seed=seed + 17 * index)
        for index, name in enumerate(others)
    ]
    rest = parts[0] + 3 * parts[1] + 9 * parts[2]
    family_codes = quantile_bin_codes(
        scores[family].to_numpy(dtype=float), 3, seed=seed + 100
    )
    return family_codes, rest


def _mutual_information(codes_i: NDArray[np.int_], codes_j: NDArray[np.int_], labels: NDArray[np.str_]) -> tuple[float, int]:
    dist = empirical_joint_distribution(codes_i, codes_j, labels)
    return float(dist.mutual_information(["Si", "Sj"], ["Y"])), int(len(dist.outcomes))


def diagnose_27_state(
    scores: pd.DataFrame,
    labels: pd.Series,
    config: RQ2ControlConfig,
) -> dict[str, Any]:
    """Compare the 3-bin rest PC1 with a 27-state product code.

    A short permuted-Y pilot decides whether full BROJA stays at B=500.
    The null mean of joint information is always estimated at B=500, because
    that mutual information does not call ECOS.
    """
    y = labels.astype(str).to_numpy()
    pilot_family = "visibility"
    codes_i, codes_rest = product_rest_codes(scores, pilot_family, seed=7_000)
    rng = np.random.default_rng(permutation_seed(config.permutation_base_seed, 2, 0))
    pilot_n = 8
    times: list[float] = []
    supports: list[int] = []
    for _draw in range(pilot_n):
        shuffled = y[rng.permutation(y.size)]
        started = time.perf_counter()
        record = solve_broja(codes_i, codes_rest, shuffled)
        times.append(time.perf_counter() - started)
        supports.append(int(record.n_outcomes))
    mean_seconds = float(np.mean(times))
    projected = 4.0 * 500.0 * mean_seconds
    if projected <= 240.0:
        broja_draws = 500
    elif 4.0 * 100.0 * mean_seconds <= 240.0:
        broja_draws = 100
    else:
        broja_draws = 50
    logger.info(
        "27-state pilot: %.3f s/call, support %.0f, projected full sweep %.1f min, BROJA B=%d",
        mean_seconds,
        float(np.mean(supports)),
        projected / 60.0,
        broja_draws,
    )
    families: list[dict[str, Any]] = []
    for index, family in enumerate(FAMILY_ORDER):
        fam_codes, rest_codes = product_rest_codes(scores, family, seed=7_000 + 100 * index)
        stream = np.random.default_rng(
            permutation_seed(config.permutation_base_seed, 2, 10 + index)
        )
        observed = solve_broja(fam_codes, rest_codes, y)
        i_null = np.empty(500, dtype=float)
        support_null = np.empty(500, dtype=int)
        atom_null = {name: np.empty(broja_draws, dtype=float) for name in ATOM_NAMES}
        notes: list[str] = []
        n_failures = 0
        n_not_cone = 0
        n_guard_lifted = 0
        for draw in range(500):
            shuffled = y[stream.permutation(y.size)]
            info, support = _mutual_information(fam_codes, rest_codes, shuffled)
            i_null[draw] = info
            support_null[draw] = support
            if draw < broja_draws:
                record = solve_broja(fam_codes, rest_codes, shuffled)
                for name, value in record.as_atoms().items():
                    atom_null[name][draw] = value
                if record.method == "failed" or not np.isfinite(record.mi_joint):
                    n_failures += 1
                    if len(notes) < 8:
                        notes.append(record.note)
                if record.method != "cone":
                    n_not_cone += 1
                if record.guard not in {"ok", ""}:
                    n_guard_lifted += 1
                    if len(notes) < 8:
                        notes.append(f"guard={record.guard}")
        finite_i = i_null[np.isfinite(i_null)]
        families.append(
            {
                "family": family,
                "i_obs": observed.mi_joint,
                "i_null_mean_b500": float(np.mean(finite_i)),
                "i_null_q95_b500": float(np.quantile(finite_i, 0.95)),
                "support_obs": observed.n_outcomes,
                "support_null_mean": float(np.mean(support_null)),
                "support_null_max": int(np.max(support_null)),
                "broja_draws": broja_draws,
                "s_obs": observed.synergy,
                "s_null_mean": float(np.nanmean(atom_null["synergy"])),
                "unique_i_obs": observed.unique_i,
                "unique_i_null_mean": float(np.nanmean(atom_null["unique_i"])),
                "method": observed.method,
                "guard": observed.guard,
                "converged": observed.converged,
                "n_failures": n_failures,
                "n_not_cone": n_not_cone,
                "n_guard_lifted": n_guard_lifted,
                "notes": notes,
            }
        )
    return {
        "pilot_family": pilot_family,
        "pilot_calls": pilot_n,
        "pilot_seconds_mean": mean_seconds,
        "pilot_support_mean": float(np.mean(supports)),
        "projected_full_broja_seconds": projected,
        "broja_draws": broja_draws,
        "i_null_draws": 500,
        "families": families,
    }


def render_figure_s12(summary: pd.DataFrame, path: Path) -> Path:
    """Observed unique information and macro-group synergy against the null."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.6, 8.15))
    grid = fig.add_gridspec(
        5,
        1,
        height_ratios=[0.16, 1.20, 0.16, 0.18, 1.70],
        hspace=0.62,
        left=0.11,
        right=0.985,
        top=0.985,
        bottom=0.07,
    )
    head_a = fig.add_subplot(grid[0, 0])
    ax_a = fig.add_subplot(grid[1, 0])
    legend_ax = fig.add_subplot(grid[2, 0])
    head_b = fig.add_subplot(grid[3, 0])
    ax_b = fig.add_subplot(grid[4, 0])
    for spare in (head_a, legend_ax, head_b):
        spare.set_axis_off()
    _draw_unique_panel(ax_a, summary)
    _draw_synergy_panel(ax_b, summary)
    _place_panel_heading(head_a, "(a)", r"Unique information")
    _place_panel_heading(head_b, "(b)", r"Macro-group synergy")
    handles, labels = ax_a.get_legend_handles_labels()
    legend_ax.legend(
        handles,
        labels,
        frameon=False,
        fontsize=7.0,
        loc="center",
        ncol=4,
        borderaxespad=0.0,
    )
    save_figure_trio(fig, path.with_suffix(""), dpi=300)
    plt.close(fig)
    return path.with_suffix(".pdf")


def _place_panel_heading(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        0.0,
        0.55,
        letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        color="#1c1a16",
        ha="left",
        va="center",
        clip_on=False,
    )
    ax.text(
        0.055,
        0.55,
        title,
        transform=ax.transAxes,
        fontsize=9.0,
        color="#1c1a16",
        ha="left",
        va="center",
        clip_on=False,
    )


def _draw_unique_panel(ax: plt.Axes, summary: pd.DataFrame) -> None:
    global_rows = summary[
        (summary["scope"] == "global") & (summary["atom"] == "unique_min")
    ]
    rest_rows = summary[
        (summary["scope"] == "one_vs_rest") & (summary["atom"] == "unique_i")
    ]
    labels: list[str] = []
    specs: list[tuple[str, str, str, str]] = []
    for left, right in _pair_order():
        specs.append(("global", "", left, right))
        labels.append(_pair_tick(left, right))
    for family in FAMILY_ORDER:
        specs.append(("one_vs_rest", "", family, "rest"))
        short = {
            "visibility": "Vis",
            "proximity": "Prox",
            "transition": "Trans",
            "similarity": "Sim",
        }
        labels.append(f"{short[family]}|rest")
    plotted = pd.concat([global_rows, rest_rows], ignore_index=True)
    _grouped_replica_bars(ax, plotted, specs, labels)
    ax.axvline(5.5, color="#c8c2b8", lw=0.6)
    ax.set_ylabel("Unique information (bits)")
    ax.set_ylim(bottom=0.0)
    ax.tick_params(axis="x", labelsize=6.5, pad=1)


def _draw_synergy_panel(ax: plt.Axes, summary: pd.DataFrame) -> None:
    block = summary[(summary["scope"] == "group") & (summary["atom"] == "synergy")]
    labels = []
    specs = []
    for group in GROUP_ORDER:
        for left, right in combinations(FAMILY_ORDER, 2):
            specs.append(("group", group, left, right))
            labels.append(_pair_tick(left, right))
    _grouped_replica_bars(ax, block, specs, labels)
    for boundary in (5.5, 11.5, 17.5):
        ax.axvline(boundary, color="#c8c2b8", lw=0.6)
    for index, group in enumerate(GROUP_ORDER):
        ax.text(
            index * 6 + 2.5,
            1.02,
            GROUP_LABELS_EN[group],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#1c1a16",
            clip_on=False,
        )
    ax.set_ylabel("Synergy (bits)")
    ax.set_ylim(bottom=0.0)
    ax.tick_params(axis="x", labelsize=5.5, pad=1)


def _pair_order() -> list[tuple[str, str]]:
    return list(combinations(FAMILY_ORDER, 2))


def _pair_tick(left: str, right: str) -> str:
    short = {"visibility": "Vis", "proximity": "Prox", "transition": "Trans", "similarity": "Sim"}
    return f"{short[left]}–{short[right]}"


def _grouped_replica_bars(
    ax: plt.Axes,
    frame: pd.DataFrame,
    specs: Sequence[tuple[str, str, str, str]],
    labels: Sequence[str],
) -> None:
    x = np.arange(len(specs), dtype=float)
    width = 0.18
    series = (
        ("R20", "a_obs", -1.5, "#1b3a4b", "R=20 observed"),
        ("R20", "a_null_mean", -0.5, "#8aa0b2", "R=20 null mean"),
        ("R60", "a_obs", 0.5, "#c47b2b", "R=60 observed"),
        ("R60", "a_null_mean", 1.5, "#e2c39a", "R=60 null mean"),
    )
    for replica, column, offset, color, label in series:
        values = []
        for scope, group, left, right in specs:
            match = frame[
                (frame["replica"] == replica)
                & (frame["scope"] == scope)
                & (frame["group"].fillna("").astype(str) == group)
                & (frame["family_i"] == left)
                & (frame["family_j"] == right)
            ]
            values.append(float(match.iloc[0][column]) if len(match) == 1 else np.nan)
        ax.bar(x + offset * width, values, width=width, color=color, label=label, zorder=2)
    ax.set_xticks(x, labels, rotation=55, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _write_html(
    path: Path,
    *,
    summary: str,
    figure_png: Path,
    parameters: Mapping[str, Any],
) -> None:
    import base64

    encoded = base64.b64encode(figure_png.read_bytes()).decode("ascii") if figure_png.exists() else ""
    image = (
        f"<img alt='Figure S12' src='data:image/png;base64,{encoded}' style='max-width:100%'/>"
        if encoded
        else ""
    )
    rows = "".join(f"<li><code>{key}</code>: {_html_escape(value)}</li>" for key, value in parameters.items())
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>RQ2 BROJA finite-sample controls</title>
<style>
body {{ font-family: Georgia, serif; margin: 2rem auto; max-width: 980px; color: #1c1a16; }}
code, pre {{ font-family: ui-monospace, monospace; }}
pre {{ background: #f7f5f1; padding: 1rem; overflow-x: auto; font-size: 0.78rem; }}
</style></head><body>
<h1>RQ2 BROJA finite-sample controls</h1>
<pre>{_html_escape(summary)}</pre>
<h2>Parameters</h2>
<ul>{rows}</ul>
<h2>Figure S12</h2>
{image}
</body></html>
"""
    atomic_write_text(path, html)


def _html_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _summary_text(
    lock: pd.DataFrame,
    column_audit: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    omega: pd.DataFrame,
    state27: Mapping[str, Any],
    solver: Mapping[str, Any],
) -> str:
    lines = [
        f"Reproduction lock max |error| = {float(lock['abs_error'].max()):.3e} bits "
        f"over {len(lock)} atoms.",
        (
            f"R=60 kept {column_audit['n_kept']} of {column_audit['n_r20_active']} "
            f"primary columns. Dropped: {column_audit['dropped_from_r20_set'] or 'none'}. "
            f"Unused columns that would pass only at R=60: "
            f"{len(column_audit['columns_that_would_pass_only_at_r60'])}."
        ),
        (
            f"27-state BROJA draws = {state27['broja_draws']} "
            f"(pilot {state27['pilot_seconds_mean']:.3f} s, "
            f"projected full sweep {state27['projected_full_broja_seconds'] / 60.0:.1f} min). "
            f"I null uses 500 shuffles."
        ),
        (
            "Solver: "
            f"calls={solver['n_calls']}, failures={solver['n_failures']}, "
            f"not_cone={solver['n_not_cone']}, guard_lifted={solver['n_guard_lifted']}, "
            f"not_converged={solver['n_not_converged']}."
        ),
        "Synergy decision (I and S both above q95 and Holm p<0.05 at R=20 and R=60):",
    ]
    for item in decisions:
        r20 = item["R20"]["passes_I_and_S"]
        r60 = item["R60"]["passes_I_and_S"]
        lines.append(
            f"  {item['group']} {item['pair_label']}: "
            f"R20={r20} R60={r60} both={item['survives_both']} "
            f"S20={item['R20']['S_obs']:.3f} (null {item['R20']['S_null_mean']:.3f}) "
            f"S60={item['R60']['S_obs']:.3f} (null {item['R60']['S_null_mean']:.3f}) "
            f"I20={item['R20']['I_obs']:.3f} I60={item['R60']['I_obs']:.3f}"
        )
    significant = omega[
        (omega["scope"] == "regime") & (omega["p_holm"] < 0.05)
    ]
    names = [
        REGIME_PUBLICATION_LABELS.get(str(row.group), str(row.group))
        for row in significant.itertuples(index=False)
    ]
    lines.append(
        "Individual regimes with Holm p<0.05 at R=60 (Mode A): "
        + (", ".join(names) if names else "none")
        + "."
    )
    for regime in FOCUS_REGIMES:
        match = omega[(omega["scope"] == "regime") & (omega["group"] == regime)]
        if match.empty:
            lines.append(f"  {REGIME_PUBLICATION_LABELS[regime]}: missing")
            continue
        row = match.iloc[0]
        lines.append(
            f"  {REGIME_PUBLICATION_LABELS[regime]}: Ω={row['omega']:+.3f} "
            f"p_holm={row['p_holm']:.3f}"
        )
    return "\n".join(lines)


class RQ2BrojaControlPipeline:
    """Lock Table S4, build the R=60 panel, then permute and recompute Omega."""

    def __init__(self, config: RQ2ControlConfig | None = None) -> None:
        self.config = config or RQ2ControlConfig()

    def run(self, *, stage: str = "all") -> dict[str, Any]:
        _limit_blas_threads()
        config = self.config
        if config.bundle_dir.resolve() in config.output_dir.resolve().parents or (
            config.output_dir.resolve() == config.bundle_dir.resolve()
        ):
            raise RuntimeError("Refusing to write the RQ2 controls into the primary bundle")
        tables = config.output_dir / "tables"
        figures = config.output_dir / "figures"
        data = config.output_dir / "data"
        for directory in (tables, figures, data):
            directory.mkdir(parents=True, exist_ok=True)

        clean_path = (
            config.bundle_dir / "reports" / "phase2_information" / "data" / "features_clean.npz"
        )
        features_r20, labels_r20 = _load_clean(clean_path)
        published_pairs = pd.read_csv(
            config.bundle_dir / "paper_bundle" / "tables" / "b1_pid_broja.csv"
        )
        published_rest = pd.read_csv(
            config.bundle_dir / "paper_bundle" / "tables" / "b1_pid_one_vs_rest.csv"
        )
        lock = reproduction_lock(
            features_r20,
            labels_r20,
            published_pairs,
            published_rest,
            atol=config.lock_atol_bits,
        )
        save_table_csv(tables / "reproduction_lock.csv", lock)
        if stage == "lock":
            return {"lock_max_abs_error": float(lock["abs_error"].max())}

        _raw, clean_r60, column_audit = assemble_r60_panel(config)
        atomic_write_json(tables / "column_audit.json", _jsonable(column_audit))
        _save_panel(data / "features_r60_clean.npz", clean_r60)
        if stage == "panel":
            return {"n_rows": int(column_audit["n_rows"]), "n_kept": int(column_audit["n_kept"])}

        features_r60, labels_r60 = _feature_matrix(clean_r60)
        scores_r20 = family_principal_scores(features_r20)
        scores_r60 = family_principal_scores(features_r60)
        tasks = build_frozen_tasks(scores_r20, labels_r20, replica="R20", replica_index=0, config=config)
        tasks.extend(
            build_frozen_tasks(scores_r60, labels_r60, replica="R60", replica_index=1, config=config)
        )
        if len(tasks) != 68:
            raise RuntimeError(f"Expected 68 BROJA tasks, found {len(tasks)}")
        self._assert_frozen_matches_lock(tasks, features_r20, labels_r20)
        logger.info(
            "Permuting %d tasks x B=%d on %d workers",
            len(tasks),
            config.n_permutations,
            config.n_workers,
        )
        started = time.perf_counter()
        raw_results = Parallel(n_jobs=config.n_workers)(
            delayed(_permutation_task)(task) for task in tasks
        )
        logger.info("Permutation sweep finished in %.1f min", (time.perf_counter() - started) / 60.0)
        summary = apply_block_holm(
            pd.DataFrame(row for result in raw_results for row in _null_summaries(result))
        )
        save_table_csv(tables / "broja_permutation_summary.csv", summary)
        _save_null_npz(tables / "broja_null_replicates.npz", raw_results)
        solver = _solver_rollup(raw_results)
        decisions = synergy_decisions(summary)
        state27 = diagnose_27_state(scores_r20, labels_r20, config)
        omega = omega_r60_report(features_r60, labels_r60)
        save_table_csv(tables / "omega_r60.csv", omega)
        figure_stem = figures / "Figure_S12"
        render_figure_s12(summary, figure_stem)
        config.manuscript_figure.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(figure_stem.with_suffix(".pdf"), config.manuscript_figure)
        text = _summary_text(lock, column_audit, decisions, omega, state27, solver)
        atomic_write_text(config.output_dir / "summary.txt", text + "\n")
        payload = {
            "lock_max_abs_error": float(lock["abs_error"].max()),
            "column_audit": column_audit,
            "solver": solver,
            "synergy_bias_n40_bits": plug_in_synergy_bias_bits(40),
            "synergy_bias_n120_bits": plug_in_synergy_bias_bits(120),
            "decisions": decisions,
            "state27": state27,
            "omega_focus_regimes": _focus_omega(omega),
            "parameters": {
                "n_permutations": config.n_permutations,
                "discretization_seed": config.discretization_seed,
                "permutation_base_seed": config.permutation_base_seed,
                "primary_r": config.primary_r,
                "stability_r": config.stability_r,
                "n_workers": config.n_workers,
            },
        }
        atomic_write_json(tables / "decision.json", _jsonable(payload))
        _write_html(
            config.output_dir / "rq2_broja_controls.html",
            summary=text,
            figure_png=figure_stem.with_suffix(".png"),
            parameters=payload["parameters"],
        )
        logger.info("\n%s", text)
        return payload

    def _assert_frozen_matches_lock(
        self,
        tasks: Sequence[Mapping[str, Any]],
        features: pd.DataFrame,
        labels: pd.Series,
    ) -> None:
        """The frozen-code solver must reproduce the published function on R=20."""
        config = _pid_config()
        scores = family_principal_scores(features)
        published = pairwise_pid_advanced(features, labels, config=config, scores=scores)
        lookup = {
            (atom.scope, atom.group or "", atom.family_i, atom.family_j): atom
            for atom in published
        }
        worst = 0.0
        for task in tasks:
            if task["replica"] != "R20" or task["kind"] != "pair":
                continue
            record = solve_broja(task["codes_i"], task["codes_j"], task["labels"])
            atom = lookup[(task["scope"], task["group"], task["family_i"], task["family_j"])]
            for name in ATOM_NAMES:
                worst = max(worst, abs(record.as_atoms()[name] - float(getattr(atom, name))))
        rest = one_vs_rest_pid(
            features, labels, config=config, scores=scores, estimators=("broja",)
        )
        rest_lookup = {atom.family: atom for atom in rest}
        for task in tasks:
            if task["replica"] != "R20" or task["kind"] != "one_vs_rest":
                continue
            record = solve_broja(task["codes_i"], task["codes_j"], task["labels"])
            atom = rest_lookup[task["family_i"]]
            mapping = {
                "mi_joint": atom.mi_joint,
                "redundancy": atom.redundancy,
                "unique_i": atom.unique_family,
                "unique_j": atom.unique_rest,
                "synergy": atom.synergy,
            }
            for name, value in mapping.items():
                worst = max(worst, abs(record.as_atoms()[name] - float(value)))
        logger.info("Frozen-code solver vs published functions: max |error|=%.3e", worst)
        if worst > 1e-6:
            raise RuntimeError(
                f"Frozen quantile codes do not reproduce the published BROJA atoms ({worst:.3e})"
            )


def _load_clean(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    payload = load_features_npz(path)
    frame = pd.DataFrame(payload["X"], columns=list(payload["feature_names"]))
    labels = pd.Series(payload["y"], name="regime")
    return frame, labels


def _save_panel(path: Path, frame: pd.DataFrame) -> None:
    labels = frame["regime"].astype(str).to_numpy()
    realizations = frame["realization"].to_numpy(dtype=int)
    values = frame.drop(columns=["regime", "realization"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=values.to_numpy(dtype=float),
        feature_names=np.asarray(list(values.columns), dtype=object),
        y=np.asarray(labels, dtype=object),
        realization_ids=realizations,
    )


def _save_null_npz(path: Path, results: Sequence[Mapping[str, Any]]) -> None:
    payload: dict[str, Any] = {
        "task_id": np.asarray([item["task_id"] for item in results], dtype=object),
    }
    for name in ATOM_NAMES:
        payload[name] = np.vstack([np.asarray(item["null"][name], dtype=float) for item in results])
    np.savez_compressed(path, **payload)


def _solver_rollup(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    notes: list[str] = []
    for item in results:
        notes.extend(str(note) for note in item["notes"] if note)
    return {
        "n_calls": int(sum(int(item["n_samples"] and item["null"]["mi_joint"].size) + 1 for item in results)),
        "n_failures": int(sum(int(item["n_failures"]) for item in results)),
        "n_not_cone": int(sum(int(item["n_not_cone"]) for item in results)),
        "n_guard_lifted": int(sum(int(item["n_guard_lifted"]) for item in results)),
        "n_not_converged": int(sum(int(item["n_not_converged"]) for item in results)),
        "max_primal_infeas": float(max(float(item["max_primal_infeas"]) for item in results)),
        "max_dual_infeas": float(max(float(item["max_dual_infeas"]) for item in results)),
        "notes": notes[:40],
        "note_counts": dict(Counter(notes).most_common(12)),
    }


def _focus_omega(omega: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for regime in FOCUS_REGIMES:
        match = omega[(omega["scope"] == "regime") & (omega["group"] == regime)]
        if match.empty:
            continue
        row = match.iloc[0]
        rows.append(
            {
                "regime": regime,
                "label": REGIME_PUBLICATION_LABELS[regime],
                "omega": float(row["omega"]),
                "p_perm": float(row["p_perm"]),
                "p_holm": float(row["p_holm"]),
                "significant": bool(float(row["p_holm"]) < 0.05),
            }
        )
    significant = omega[(omega["scope"] == "regime") & (omega["p_holm"] < 0.05)]
    rows.append(
        {
            "regime": "_all_significant",
            "labels": [
                REGIME_PUBLICATION_LABELS.get(str(group), str(group))
                for group in significant["group"].tolist()
            ],
        }
    )
    return rows
