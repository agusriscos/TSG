"""Sampling-stride control for Lorenz and Rössler.

The physical delay is a stride on a longer RK4 record, so the retained
series still has ``N=1500`` samples. Embedding delay of RN, kNN and OPN
stays at the canonical value 1 on that retained series. ``tau_AMI`` is the
first local minimum of average mutual information and is evaluated, not
only recorded.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from tsg.audit.classification import _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.control_common import PAPER_REGIMES, refuse_primary_cache, write_control_html
from tsg.audit.ensemble import (
    _prepare_series_for_method,
    load_generator_suite_config,
    realization_seed,
)
from tsg.audit.features import feature_name
from tsg.audit.hard_frontiers_difficulty import difficulty_noise_seed
from tsg.audit.health import diagnose_and_clean
from tsg.audit.surrogates import _paired_wilcoxon, _surrogate_seed
from tsg.descriptors.base import DESCRIPTOR_IDS
from tsg.descriptors.config import DescriptorConfig
from tsg.descriptors.pipeline import DescriptorPipeline
from tsg.generators.config import GeneratorSuiteConfig
from tsg.generators.perturbations import add_white_noise_snr
from tsg.generators.registry import REGIME_LABELS, build_generator
from tsg.generators.surrogates import make_surrogate
from tsg.graphs.config import TS2GSuiteConfig
from tsg.graphs.registry import build_transformers

logger = logging.getLogger(__name__)

SYSTEMS: tuple[str, ...] = ("lorenz", "rossler")
METHODS: tuple[str, ...] = ("RN", "kNN", "OPN", "dHVG", "STN")
N_EFF = 1500
N_REALIZATIONS = 20
MASTER_SEED = 42
AMI_BINS = 16


def average_mutual_information(
    values: NDArray[np.floating],
    tau: int,
    *,
    n_bins: int = AMI_BINS,
) -> float:
    """Histogram mutual information of ``(x_t, x_{t+tau})``, in bits."""
    series = np.asarray(values, dtype=float).ravel()
    if tau < 1 or series.size <= tau + 2:
        return float("nan")
    left = series[:-tau]
    right = series[tau:]
    hist, _, _ = np.histogram2d(left, right, bins=n_bins)
    total = float(hist.sum())
    if total <= 0.0:
        return float("nan")
    joint = hist / total
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mask = joint > 0.0
    expected = px[:, None] * py[None, :]
    mi = float(np.sum(joint[mask] * np.log(joint[mask] / expected[mask])))
    return mi / float(np.log(2.0))


def first_ami_minimum(curve: NDArray[np.floating]) -> int:
    """First local minimum of an AMI curve whose entry 0 is lag 1.

    Parameters
    ----------
    curve
        AMI at lags ``1, 2, ..., len(curve)``.

    Returns
    -------
    int
        Lag (in samples) of the first strict local minimum. If the curve
        never turns up, the lag of the smallest value is returned.
    """
    values = np.asarray(curve, dtype=float)
    for index in range(1, values.size - 1):
        if (
            np.isfinite(values[index])
            and values[index] < values[index - 1]
            and values[index] <= values[index + 1]
        ):
            return int(index + 1)
    finite = np.where(np.isfinite(values), values, np.inf)
    return int(np.argmin(finite) + 1)


def stride_series(values: NDArray[np.floating], tau: int, n_eff: int) -> NDArray[np.floating]:
    """Keep every ``tau``-th sample and require length ``n_eff``."""
    if tau < 1:
        raise ValueError(f"tau must be positive, got {tau}")
    retained = np.asarray(values, dtype=float).ravel()[::tau]
    if retained.size < n_eff:
        raise ValueError(
            f"Strided series has length {retained.size}, shorter than N_eff={n_eff}"
        )
    return retained[:n_eff].copy()


def lags_for_system(system: str, tau_ami: int) -> tuple[int, ...]:
    """Sampling strides evaluated for one flow, including ``tau_AMI``."""
    if system == "lorenz":
        base = [1, 5, 10]
    elif system == "rossler":
        base = [1, 5, 10, 20]
    else:
        raise KeyError(system)
    base.append(int(tau_ami))
    return tuple(sorted(set(base)))


@dataclass(frozen=True)
class TauSubsampleConfig:
    """Configuration for the Lorenz/Rössler stride control."""

    output_dir: Path
    n_eff: int = N_EFF
    n_realizations: int = N_REALIZATIONS
    seed: int = MASTER_SEED
    ami_max_lag_lorenz: int = 80
    ami_max_lag_rossler: int = 200


class TauSubsampleControl:
    """Original-versus-IAAFT and clean-versus-noisy stride audit."""

    def __init__(self, config: TauSubsampleConfig) -> None:
        self.config = config

    def run(self) -> dict[str, pd.DataFrame]:
        """Generate the stride panel and write KL, AUROC and separability tables."""
        output = refuse_primary_cache(self.config.output_dir)
        tables = output / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        generator_config = load_generator_suite_config()
        ami_rows, grids = self._ami_grids(generator_config)
        pd.DataFrame(ami_rows).to_csv(tables / "ami_curve.csv", index=False)
        audit = AuditConfig(
            n_steps=self.config.n_eff,
            n_realizations=self.config.n_realizations,
            seed=self.config.seed,
            n_folds=5,
            brownian_mode="levels",
            methods=METHODS,
            regimes=PAPER_REGIMES,
            variance_eps=1e-12,
        )
        transformers = {
            item.method: item
            for item in build_transformers(TS2GSuiteConfig(methods=METHODS))
        }
        pipeline = DescriptorPipeline(config=DescriptorConfig())
        descriptor_rows: list[dict[str, object]] = []
        kl_rows: list[dict[str, object]] = []
        for system, grid in grids.items():
            dt = _system_dt(system, generator_config)
            for tau in grid:
                for realization in range(self.config.n_realizations):
                    clean = self._retained_clean(
                        system, tau, realization, generator_config
                    )
                    observed = {
                        "inf": clean,
                        "20": _noise(clean, system, realization, tau, 20.0),
                        "10": _noise(clean, system, realization, tau, 10.0),
                    }
                    jobs = [
                        ("inf", "original", observed["inf"]),
                        ("inf", "iaaft", _iaaft(observed["inf"], system, realization, tau)),
                        ("20", "original", observed["20"]),
                        ("20", "iaaft", _iaaft(observed["20"], system, realization, tau)),
                        ("10", "original", observed["10"]),
                    ]
                    for snr, kind, series in jobs:
                        extracted = _extract(
                            series,
                            dataset_id=system,
                            audit=audit,
                            transformers=transformers,
                            pipeline=pipeline,
                        )
                        for method, values in extracted["descriptors"].items():
                            for descriptor, value in values.items():
                                descriptor_rows.append(
                                    _meta(system, realization, tau, dt, snr, kind, method)
                                    | {"descriptor": descriptor, "value": value}
                                )
                        kl_rows.append(
                            _meta(system, realization, tau, dt, snr, "original" if kind == "original" else kind, "dHVG")
                            | {"kl_inout": extracted["kl_inout"]}
                        )
                    logger.info(
                        "Stride %s tau=%d realization %d/%d",
                        system,
                        tau,
                        realization + 1,
                        self.config.n_realizations,
                    )
        descriptors = pd.DataFrame(descriptor_rows)
        kl = pd.DataFrame(kl_rows)
        descriptors.to_csv(tables / "descriptors_long.csv", index=False)
        kl.to_csv(tables / "dhvg_kl_long.csv", index=False)
        kl_summary = _kl_summary(kl)
        auroc = _method_auroc(descriptors, audit)
        binary = _binary_separability(descriptors, audit)
        kl_summary.to_csv(tables / "dhvg_kl_summary.csv", index=False)
        auroc.to_csv(tables / "original_vs_iaaft_auroc.csv", index=False)
        binary.to_csv(tables / "lorenz_rossler_separability_snr10.csv", index=False)
        (tables / "tau_grid.json").write_text(
            json.dumps({system: list(grid) for system, grid in grids.items()}, indent=2),
            encoding="utf-8",
        )
        figure = _figure(kl_summary)
        figure_path = output / "figures" / "dhvg_kl_vs_tau.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=150)
        png = figure_path.read_bytes()
        plt.close(figure)
        write_control_html(
            output / "report.html",
            title="Sampling stride on Lorenz and Rossler",
            paragraphs=[
                "Retained length is N=1500. The stride is the physical sampling "
                "step; RN, kNN and OPN keep embedding tau=1 on the retained series. "
                "tau_AMI is an evaluated grid point. Original-versus-IAAFT AUROC "
                "replaces the saturated Lorenz-versus-Rossler task at 20 dB. "
                "Binary separability is reported only at 10 dB.",
                "D_KL is summarized at SNR = inf and SNR = 20 dB.",
            ],
            tables={
                "dHVG KL": kl_summary,
                "Original vs IAAFT": auroc,
                "Lorenz vs Rossler at 10 dB": binary,
            },
            figure_png=png,
            slug="tau_subsample",
        )
        return {"kl": kl_summary, "auroc": auroc, "binary": binary}

    def _ami_grids(
        self, generator_config: GeneratorSuiteConfig
    ) -> tuple[list[dict[str, object]], dict[str, tuple[int, ...]]]:
        rows: list[dict[str, object]] = []
        grids: dict[str, tuple[int, ...]] = {}
        for system in SYSTEMS:
            max_lag = (
                self.config.ami_max_lag_lorenz
                if system == "lorenz"
                else self.config.ami_max_lag_rossler
            )
            curves = []
            for realization in range(self.config.n_realizations):
                clean = self._retained_clean(system, 1, realization, generator_config)
                curve = np.array(
                    [
                        average_mutual_information(clean, lag)
                        for lag in range(1, max_lag + 1)
                    ]
                )
                curves.append(curve)
                for lag, value in enumerate(curve, start=1):
                    rows.append(
                        {
                            "system": system,
                            "realization": realization,
                            "tau": lag,
                            "ami_bits": float(value),
                        }
                    )
            mean_curve = np.nanmean(np.vstack(curves), axis=0)
            tau_ami = first_ami_minimum(mean_curve)
            grids[system] = lags_for_system(system, tau_ami)
            logger.info("%s tau_AMI=%d grid=%s", system, tau_ami, grids[system])
            rows.append(
                {
                    "system": system,
                    "realization": -1,
                    "tau": tau_ami,
                    "ami_bits": float(mean_curve[tau_ami - 1]),
                }
            )
        return rows, grids

    def _retained_clean(
        self,
        system: str,
        tau: int,
        realization: int,
        generator_config: GeneratorSuiteConfig,
    ) -> NDArray[np.floating]:
        seed = realization_seed(self.config.seed, system, realization)
        config = replace(
            generator_config,
            global_params=replace(
                generator_config.global_params,
                n_steps=self.config.n_eff * int(tau),
                seed=seed,
                n_samples=1,
            ),
        )
        series = build_generator(system, config).generate(
            self.config.n_eff * int(tau), seed=seed
        )
        return stride_series(series.values, tau, self.config.n_eff)


def _system_dt(system: str, generator_config: GeneratorSuiteConfig) -> float:
    generator = build_generator(system, generator_config)
    dt = float(generator.params.dt)
    expected = 0.02 if system == "lorenz" else 0.05
    if abs(dt - expected) > 1e-12:
        raise RuntimeError(f"{system} dt is {dt}, expected {expected}")
    return dt


def _noise(
    clean: NDArray[np.floating],
    system: str,
    realization: int,
    tau: int,
    snr_db: float,
) -> NDArray[np.floating]:
    seed = difficulty_noise_seed(MASTER_SEED, system, realization, N_EFF, snr_db)
    if tau != 1:
        seed += 1_000_003 * int(tau)
    return add_white_noise_snr(clean, snr_db, np.random.default_rng(seed))


def _iaaft(
    observed: NDArray[np.floating],
    system: str,
    realization: int,
    tau: int,
) -> NDArray[np.floating]:
    base = realization_seed(MASTER_SEED, system, realization)
    seed = _surrogate_seed(base, "iaaft", realization)
    if tau != 1:
        seed += 100_003 * int(tau)
    return make_surrogate(observed, "iaaft", np.random.default_rng(seed))


def _meta(
    system: str,
    realization: int,
    tau: int,
    dt: float,
    snr: str,
    kind: str,
    method: str,
) -> dict[str, object]:
    return {
        "system": system,
        "realization": realization,
        "tau": tau,
        "dt": dt,
        "horizon": float(tau) * dt,
        "snr": snr,
        "kind": kind,
        "method": method,
    }


def _extract(
    series: NDArray[np.floating],
    *,
    dataset_id: str,
    audit: AuditConfig,
    transformers: dict,
    pipeline: DescriptorPipeline,
) -> dict[str, object]:
    descriptors: dict[str, dict[str, float]] = {}
    kl_inout = float("nan")
    for method in METHODS:
        prepared = _prepare_series_for_method(series, dataset_id, method, audit)
        graph = transformers[method].transform(
            prepared, dataset_id, regime=REGIME_LABELS[dataset_id]
        )
        result = pipeline.compute(
            graph.graph,
            dataset_id=dataset_id,
            method=method,
            regime=REGIME_LABELS[dataset_id],
            family=graph.family,
        )
        descriptors[method] = {name: float(result.values[name]) for name in DESCRIPTOR_IDS}
        if method == "dHVG":
            kl_inout = float(result.extras.get("kl_inout", float("nan")))
    return {"descriptors": descriptors, "kl_inout": kl_inout}


def _kl_summary(kl: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    paired = kl.loc[kl["snr"].isin(["inf", "20"])]
    for (system, tau, snr), block in paired.groupby(["system", "tau", "snr"], sort=True):
        original = block.loc[block["kind"] == "original"].sort_values("realization")
        iaaft = block.loc[block["kind"] == "iaaft"].sort_values("realization")
        merged = original.merge(
            iaaft, on=["system", "realization", "tau", "snr"], suffixes=("_orig", "_iaaft")
        )
        orig = merged["kl_inout_orig"].to_numpy(dtype=float)
        surr = merged["kl_inout_iaaft"].to_numpy(dtype=float)
        labels = np.concatenate([np.ones(orig.size), np.zeros(surr.size)])
        scores = np.concatenate([orig, surr])
        if np.unique(labels).size < 2 or not np.isfinite(scores).all() or np.nanstd(scores) == 0.0:
            auroc = float("nan")
        else:
            auroc = float(roc_auc_score(labels, scores))
        test = _paired_wilcoxon(orig, surr)
        rows.append(
            {
                "system": system,
                "tau": int(tau),
                "snr": snr,
                "kl_median_original": float(np.median(orig)),
                "kl_median_iaaft": float(np.median(surr)),
                "auroc": auroc,
                "wilcoxon_p": float(test["p_value"]),
                "n_pairs": int(test["n_pairs"]),
            }
        )
    return pd.DataFrame(rows)


def _wide_features(descriptors: pd.DataFrame) -> pd.DataFrame:
    keep = descriptors.copy()
    keep["column"] = [
        feature_name(method, descriptor)
        for method, descriptor in zip(keep["method"], keep["descriptor"])
    ]
    index = ["system", "realization", "tau", "snr", "kind"]
    wide = keep.pivot_table(index=index, columns="column", values="value", aggfunc="first")
    return wide.reset_index()


def _method_auroc(descriptors: pd.DataFrame, audit: AuditConfig) -> pd.DataFrame:
    wide = _wide_features(descriptors)
    wide = wide.loc[wide["snr"].isin(["inf", "20"]) & wide["kind"].isin(["original", "iaaft"])]
    models = _make_models(audit.seed, rf_n_jobs=1)
    views = {
        "RN": ["RN"],
        "kNN": ["kNN"],
        "OPN": ["OPN"],
        "dHVG": ["dHVG"],
        "Transition": ["STN", "OPN"],
    }
    rows: list[dict[str, object]] = []
    for (system, tau, snr), block in wide.groupby(["system", "tau", "snr"], sort=True):
        y = (block["kind"] == "original").astype(int)
        health = diagnose_and_clean(
            block.drop(columns=["system", "realization", "tau", "snr", "kind"]),
            audit,
        )
        cleaned = health.x_clean
        for view, methods in views.items():
            columns = [c for c in cleaned.columns if any(f"__{method}__" in c for method in methods)]
            if not columns or int(y.value_counts().min()) < 2:
                continue
            x_view = cleaned.loc[:, columns]
            for model_name, model in models.items():
                score = _binary_cv_auroc(x_view, y, model, audit.seed)
                rows.append(
                    {
                        "system": system,
                        "tau": int(tau),
                        "snr": snr,
                        "view": view,
                        "model": model_name,
                        "auroc_mean": score,
                    }
                )
    return pd.DataFrame(rows)


def _binary_cv_auroc(frame: pd.DataFrame, y: pd.Series, model, seed: int) -> float:
    labels = y.to_numpy()
    matrix = frame.to_numpy(dtype=float)
    n_splits = min(5, int(pd.Series(labels).value_counts().min()))
    if n_splits < 2:
        return float("nan")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: list[float] = []
    for train_idx, test_idx in splitter.split(matrix, labels):
        if np.unique(labels[test_idx]).size < 2:
            continue
        fitted = clone(model)
        fitted.fit(matrix[train_idx], labels[train_idx])
        proba = fitted.predict_proba(matrix[test_idx])[:, 1]
        scores.append(float(roc_auc_score(labels[test_idx], proba)))
    return float(np.mean(scores)) if scores else float("nan")


def _binary_separability(descriptors: pd.DataFrame, audit: AuditConfig) -> pd.DataFrame:
    wide = _wide_features(descriptors)
    block = wide.loc[(wide["snr"] == "10") & (wide["kind"] == "original")]
    shared = sorted(set(block.loc[block["system"] == "lorenz", "tau"]) & set(block.loc[block["system"] == "rossler", "tau"]))
    models = _make_models(audit.seed, rf_n_jobs=1)
    views = {"Proximity": ["RN", "kNN"], "OPN": ["OPN"], "Transition": ["STN", "OPN"]}
    rows: list[dict[str, object]] = []
    for tau in shared:
        panel = block.loc[block["tau"] == tau].copy()
        y = panel["system"].astype(str)
        health = diagnose_and_clean(
            panel.drop(columns=["system", "realization", "tau", "snr", "kind"]),
            audit,
        )
        cleaned = health.x_clean
        for view, methods in views.items():
            columns = [c for c in cleaned.columns if any(f"__{method}__" in c for method in methods)]
            if not columns:
                continue
            x_view = cleaned.loc[:, columns]
            for model_name, model in models.items():
                f1_mean, auroc = _two_class_scores(x_view, y, model, audit.seed)
                rows.append(
                    {
                        "tau": int(tau),
                        "snr": "10",
                        "view": view,
                        "model": model_name,
                        "macro_f1": f1_mean,
                        "auroc": auroc,
                    }
                )
    return pd.DataFrame(rows)


def _two_class_scores(frame: pd.DataFrame, y: pd.Series, model, seed: int) -> tuple[float, float]:
    labels = y.to_numpy()
    matrix = frame.to_numpy(dtype=float)
    classes = sorted(set(labels.tolist()))
    n_splits = min(5, int(pd.Series(labels).value_counts().min()))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    f1s: list[float] = []
    aucs: list[float] = []
    for train_idx, test_idx in splitter.split(matrix, labels):
        fitted = clone(model)
        fitted.fit(matrix[train_idx], labels[train_idx])
        pred = fitted.predict(matrix[test_idx])
        f1s.append(
            float(f1_score(labels[test_idx], pred, average="macro", labels=classes, zero_division=0))
        )
        if np.unique(labels[test_idx]).size < 2:
            continue
        proba = fitted.predict_proba(matrix[test_idx])
        positive = list(fitted.named_steps["clf"].classes_).index("lorenz")
        binary = (labels[test_idx] == "lorenz").astype(int)
        aucs.append(float(roc_auc_score(binary, proba[:, positive])))
    return (
        float(np.mean(f1s)) if f1s else float("nan"),
        float(np.mean(aucs)) if aucs else float("nan"),
    )


def _figure(summary: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    for ax, system in zip(axes, SYSTEMS):
        for snr, color in (("inf", "#4c78a8"), ("20", "#e45756")):
            block = summary.loc[(summary["system"] == system) & (summary["snr"] == snr)]
            block = block.sort_values("tau")
            ax.plot(block["tau"], block["kl_median_original"], marker="o", color=color, label=f"SNR {snr}")
        ax.set_title(system)
        ax.set_xlabel(r"stride $\tau$")
        ax.set_ylabel(r"median $D_{KL}$")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
