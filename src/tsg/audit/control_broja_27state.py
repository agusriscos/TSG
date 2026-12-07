"""27-state BROJA one-versus-rest atoms with a label-permutation null.

The product code and the permutation stream match
:func:`tsg.audit.rq2_broja_controls.diagnose_27_state` (seed ``7000``,
``permutation_base_seed=91337421``, replica index 2). Every atom is
summarized at ``B=100``. The archived ``decision.json`` is read and not
rewritten.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tsg.audit.control_common import (
    BROJA_DECISION,
    FEATURES_N1500,
    refuse_primary_cache,
    write_control_html,
)
from tsg.audit.information import family_principal_scores
from tsg.audit.o_information_bootstrap import holm_adjust
from tsg.audit.rq1_pipeline import features_frame_from_npz
from tsg.audit.rq2_broja_controls import (
    ATOM_NAMES,
    FAMILY_ORDER,
    PERMUTATION_BASE_SEED,
    permutation_seed,
    product_rest_codes,
    right_tailed_pvalue,
    solve_broja,
)

logger = logging.getLogger(__name__)

PRODUCT_SEED = 7_000
N_DRAWS = 100
ATOM_COLUMNS: tuple[tuple[str, str], ...] = (
    ("unique_i", "U_i"),
    ("unique_j", "U_rest"),
    ("redundancy", "R"),
    ("synergy", "S"),
    ("mi_joint", "I"),
)


@dataclass(frozen=True)
class Broja27Config:
    """Configuration for the 27-state BROJA control."""

    output_dir: Path
    features_npz: Path = FEATURES_N1500
    decision_json: Path = BROJA_DECISION
    n_draws: int = N_DRAWS
    product_seed: int = PRODUCT_SEED
    permutation_base_seed: int = PERMUTATION_BASE_SEED


def summarize_family_draws(
    observed: dict[str, float],
    null: dict[str, NDArray[np.floating]],
) -> list[dict[str, float]]:
    """Right-tailed summaries for one family, before Holm adjustment.

    Parameters
    ----------
    observed
        Atom name to observed value, using ``ATOM_NAMES``.
    null
        Atom name to the length-``B`` null draws.
    """
    rows: list[dict[str, float]] = []
    for atom in ATOM_NAMES:
        samples = np.asarray(null[atom], dtype=float)
        finite = samples[np.isfinite(samples)]
        obs = float(observed[atom])
        mean = float(np.mean(finite)) if finite.size else float("nan")
        q95 = float(np.quantile(finite, 0.95)) if finite.size else float("nan")
        rows.append(
            {
                "atom": atom,
                "a_obs": obs,
                "null_mean": mean,
                "q95": q95,
                "delta": obs - mean if np.isfinite(obs) and np.isfinite(mean) else float("nan"),
                "p_right": right_tailed_pvalue(obs, samples),
                "n_finite": float(finite.size),
            }
        )
    return rows


def apply_atom_holm(frame: pd.DataFrame) -> pd.DataFrame:
    """Holm adjustment across families, separately for each atom."""
    out = frame.copy()
    out["p_holm"] = np.nan
    for atom, index in out.groupby("atom", sort=False).groups.items():
        del atom
        positions = list(index)
        adjusted = holm_adjust([float(out.at[pos, "p_right"]) for pos in positions])
        for pos, value in zip(positions, adjusted):
            out.at[pos, "p_holm"] = value
    return out


class Broja27StateControl:
    """Recompute the four-family 27-state BROJA null at ``B=100``."""

    def __init__(self, config: Broja27Config) -> None:
        self.config = config

    def run(self) -> pd.DataFrame:
        """Write the atom table, the wide family table, and the HTML report."""
        config = self.config
        output = refuse_primary_cache(config.output_dir)
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        features, labels = features_frame_from_npz(config.features_npz)
        scores = family_principal_scores(features)
        y = labels.astype(str).to_numpy()
        logger.info(
            "27-state BROJA on %d samples, B=%d, product seed %d",
            y.size,
            config.n_draws,
            config.product_seed,
        )
        long_rows: list[dict[str, Any]] = []
        null_store: dict[str, NDArray[np.floating]] = {}
        for index, family in enumerate(FAMILY_ORDER):
            fam_codes, rest_codes = product_rest_codes(
                scores, family, seed=config.product_seed + 100 * index
            )
            stream = np.random.default_rng(
                permutation_seed(config.permutation_base_seed, 2, 10 + index)
            )
            observed = solve_broja(fam_codes, rest_codes, y)
            atoms = observed.as_atoms()
            null = {name: np.empty(config.n_draws, dtype=float) for name in ATOM_NAMES}
            for draw in range(config.n_draws):
                shuffled = y[stream.permutation(y.size)]
                record = solve_broja(fam_codes, rest_codes, shuffled)
                for name, value in record.as_atoms().items():
                    null[name][draw] = value
            for row in summarize_family_draws(atoms, null):
                row["family"] = family
                row["n_outcomes"] = int(observed.n_outcomes)
                row["solver"] = observed.method
                row["n_draws"] = int(config.n_draws)
                long_rows.append(row)
            null_store[family] = np.column_stack([null[name] for name in ATOM_NAMES])
            logger.info(
                "27-state %-12s U_i=%.6f U_rest=%.6f S=%.6f I=%.6f solver=%s",
                family,
                atoms["unique_i"],
                atoms["unique_j"],
                atoms["synergy"],
                atoms["mi_joint"],
                observed.method,
            )
        long_frame = apply_atom_holm(pd.DataFrame(long_rows))
        wide = _wide_table(long_frame)
        archived = _archived_unique(config.decision_json)
        wide = wide.merge(archived, on="family", how="left")
        wide["unique_i_abs_error"] = (wide["U_i"] - wide["archived_unique_i"]).abs()
        max_error = float(wide["unique_i_abs_error"].max())
        if max_error > 1e-6:
            raise RuntimeError(
                f"27-state unique information does not reproduce decision.json "
                f"(max |error|={max_error:.3e})"
            )
        transition = wide.loc[wide["family"] == "transition"].iloc[0]
        transition_significant = bool(float(transition["U_i_p_holm"]) < 0.05)
        long_path = tables / "broja_27state_atoms.csv"
        wide_path = tables / "broja_27state_wide.csv"
        long_frame.to_csv(long_path, index=False)
        wide.to_csv(wide_path, index=False)
        np.savez_compressed(
            tables / "broja_27state_null_draws.npz",
            atom_names=np.asarray(ATOM_NAMES, dtype=object),
            **null_store,
        )
        payload = {
            "n_draws": config.n_draws,
            "product_seed": config.product_seed,
            "permutation_base_seed": config.permutation_base_seed,
            "features_npz": str(config.features_npz),
            "max_unique_i_abs_error": max_error,
            "transition_U_i": float(transition["U_i"]),
            "transition_U_i_p_holm": float(transition["U_i_p_holm"]),
            "transition_unique_significant_holm_0.05": transition_significant,
        }
        (tables / "broja_27state_summary.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        figure = _figure(wide)
        figure_path = output / "figures" / "broja_27state_unique.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=150)
        png = figure_path.read_bytes()
        plt.close(figure)
        note = (
            f"Transition unique information is {transition['U_i']:.6f} bits "
            f"(archived {transition['archived_unique_i']:.6f}), "
            f"null mean {transition['U_i_null_mean']:.6f}, "
            f"p_Holm={transition['U_i_p_holm']:.4g}. "
            + (
                "It remains significant at Holm 0.05."
                if transition_significant
                else "It is NOT significant at Holm 0.05 on the 27-state alphabet."
            )
        )
        write_control_html(
            output / "report.html",
            title="BROJA 27-state unique information",
            paragraphs=[
                "Product code 3^3 of the other three family PC1s, B=100 label "
                "permutations, seeds matched to diagnose_27_state. "
                "decision.json was not modified.",
                note,
                f"Maximum |U_i - archived U_i| = {max_error:.3e} bits.",
            ],
            tables={"Wide family table": wide, "Atoms": long_frame},
            figure_png=png,
            slug="broja_27state",
        )
        logger.info("%s", note)
        return wide


def _wide_table(long_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family, block in long_frame.groupby("family", sort=False):
        row: dict[str, Any] = {"family": family}
        for atom, label in ATOM_COLUMNS:
            item = block.loc[block["atom"] == atom].iloc[0]
            row[label] = float(item["a_obs"])
            row[f"{label}_null_mean"] = float(item["null_mean"])
            row[f"{label}_q95"] = float(item["q95"])
            row[f"{label}_p_right"] = float(item["p_right"])
            row[f"{label}_p_holm"] = float(item["p_holm"])
        rows.append(row)
    order = {name: index for index, name in enumerate(FAMILY_ORDER)}
    frame = pd.DataFrame(rows)
    return frame.sort_values("family", key=lambda s: s.map(order)).reset_index(drop=True)


def _archived_unique(path: Path) -> pd.DataFrame:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    families = payload["state27"]["families"]
    return pd.DataFrame(
        {
            "family": [str(item["family"]) for item in families],
            "archived_unique_i": [float(item["unique_i_obs"]) for item in families],
            "archived_unique_i_null_mean": [
                float(item["unique_i_null_mean"]) for item in families
            ],
        }
    )


def _figure(wide: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(wide))
    ax.bar(x - 0.15, wide["U_i"], width=0.3, label=r"Observed $U_i$", color="#4c78a8")
    ax.bar(
        x + 0.15,
        wide["U_i_null_mean"],
        width=0.3,
        label=r"Null mean",
        color="#f28e2b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(wide["family"], rotation=15)
    ax.set_ylabel("bits")
    ax.set_title("27-state unique information versus the permutation null")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
