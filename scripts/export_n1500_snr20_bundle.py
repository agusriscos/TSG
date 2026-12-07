#!/usr/bin/env python3
"""Export graphs/tables/resources for the N=1500 / SNR=20 dB evaluation cell.

Writes the paper tree under ``outputs/n1500_snr20_bundle/``.

This cell is a fixed evaluation condition (long series under observational noise),
not an operating point chosen by the B3 difficulty headline protocol.

Blocks:
  B3 hard frontiers — rebuilt from the difficulty-cell ensemble cache
  B1 information    — same preloaded records (SNR=20 panel)
  B5 phase maps     — light N×SNR landscape including this cell (all paper regimes)
  B2 surrogates     — N=1500 originals with observational SNR=20, then Shuffled/FT/IAAFT
  B4 invariance     — N=1500 clean originals + controlled transforms (no cell SNR)

Usage
-----
  .venv/bin/python scripts/export_n1500_snr20_bundle.py
  .venv/bin/python scripts/export_n1500_snr20_bundle.py --skip-phase-maps
  .venv/bin/python scripts/export_n1500_snr20_bundle.py --only-surrogates
  .venv/bin/python scripts/export_n1500_snr20_bundle.py --only-invariance
  .venv/bin/python scripts/export_n1500_snr20_bundle.py --only-phase-maps
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tsg.audit.artifacts import atomic_write_json, atomic_write_text, default_workers
from tsg.audit.config import AuditConfig, apply_profile
from tsg.audit.ensemble import load_generator_suite_config, versioned_cache_dir
from tsg.audit.hard_frontiers_difficulty import (
    GridPoint,
    _generate_cell_records,
    _load_checkpoint_frame,
    evaluate_views,
    pairwise_f1_differences,
    plot_binary_critical_pairs,
    plot_difficulty_curve,
    write_headline_ablation_artifacts,
)
from tsg.audit.health import diagnose_and_clean
from tsg.audit.information import InformationAuditPipeline
from tsg.audit.phase_maps import PhaseMapsAuditConfig, PhaseMapsAuditPipeline
from tsg.audit.pipeline import AuditPipeline
from tsg.audit.invariance import InvarianceAuditConfig, InvarianceAuditPipeline
from tsg.audit.surrogates import SurrogateAuditConfig, SurrogateAuditPipeline
from tsg.descriptors.config import DescriptorConfig
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "n1500_snr20_bundle"
HF_REPORT = ROOT / "outputs" / "reports" / "phase2_hard_frontiers"
HF_CONFIG = ROOT / "configs" / "phase2_hard_frontiers.yaml"
PM_CONFIG = ROOT / "configs" / "phase2_phase_maps.yaml"
SURR_CONFIG = ROOT / "configs" / "phase2_surrogates.yaml"
INV_CONFIG = ROOT / "configs" / "phase2_invariance.yaml"

N_STEPS = 1500
SNR_DB = 20.0
DIFFICULTY_R = 20
# Light B5 landscape: keeps all paper regimes, includes evaluation cell (1500, 20),
# drops fine SNR steps (-5/5) and short N (100/250) to cut ~half the paper grid.
PHASE_N_GRID: tuple[int, ...] = (500, 1000, 1500)
PHASE_SNR_GRID: tuple[float | None, ...] = (None, 20.0, 10.0, 0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package N=1500 / SNR=20 dB artifacts into a separate output tree."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--source-hf",
        type=Path,
        default=HF_REPORT,
        help="Existing phase2_hard_frontiers report (difficulty cache + curve).",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--skip-phase-maps",
        action="store_true",
        help="Do not recompute the B5 single cell (still writes a STATUS note).",
    )
    parser.add_argument(
        "--skip-information",
        action="store_true",
        help="Skip B1 information audit on the SNR=20 records.",
    )
    parser.add_argument(
        "--skip-hard-frontiers",
        action="store_true",
        help="Skip rebuilding the B3 audit panel (still copies difficulty slices).",
    )
    parser.add_argument(
        "--skip-surrogates",
        action="store_true",
        help="Skip B2 surrogate audit at N=1500 / SNR=20 (writes STATUS instead).",
    )
    parser.add_argument(
        "--only-surrogates",
        action="store_true",
        help="Only run B2 + flat publish (skip B3/B1/B5/B4 rebuild).",
    )
    parser.add_argument(
        "--skip-invariance",
        action="store_true",
        help="Skip B4 clean invariance at N=1500 (leave existing artifacts).",
    )
    parser.add_argument(
        "--only-invariance",
        action="store_true",
        help="Only run B4 (clean N=1500) + flat publish.",
    )
    parser.add_argument(
        "--only-phase-maps",
        action="store_true",
        help=(
            "Only run B5 light landscape "
            f"N={list(PHASE_N_GRID)} × SNR={[ 'inf' if s is None else s for s in PHASE_SNR_GRID ]} "
            "+ flat publish (all paper regimes)."
        ),
    )
    return parser.parse_args()


def _evaluation_cell_from_curve(curve: pd.DataFrame) -> GridPoint:
    """Pull Macro-F1 stats for the fixed N×SNR evaluation cell from the curve."""
    cell = curve[
        (curve["n_steps"] == N_STEPS)
        & (curve["snr_db"].astype(float) == float(SNR_DB))
        & (curve["view"] == "full")
        & (curve["model"] == "random_forest")
    ]
    if cell.empty:
        raise RuntimeError(
            f"difficulty_curve.csv has no full/RF row for N={N_STEPS} SNR={SNR_DB}"
        )
    row = cell.iloc[0]
    return GridPoint(
        n_steps=N_STEPS,
        snr_db=float(SNR_DB),
        macro_f1_mean=float(row["macro_f1_mean"]),
        macro_f1_std=float(row["macro_f1_std"]),
        ci_low=float(row["macro_f1_ci_low"]),
        ci_high=float(row["macro_f1_ci_high"]),
    )


def _write_status(path: Path, title: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, f"# {title}\n\n{body.rstrip()}\n")


def _flat_publish(reports: Path, bundle: Path) -> None:
    """Copy PNG figures and CSV tables into the flat paper bundle."""
    fig_dst = bundle / "figures"
    tab_dst = bundle / "tables"
    fig_dst.mkdir(parents=True, exist_ok=True)
    tab_dst.mkdir(parents=True, exist_ok=True)
    mapping = {
        "phase2_hard_frontiers": "b3_hard",
        "phase2_information": "b1",
        "phase2_surrogates": "b2_surr",
        "phase2_invariance": "b4_inv",
        "phase2_phase_maps": "b5_phase",
    }
    for dirname, prefix in mapping.items():
        src = reports / dirname
        if not src.exists():
            continue
        fig_dirs = [src / "figures", src]
        seen: set[str] = set()
        for fig_dir in fig_dirs:
            if not fig_dir.exists():
                continue
            for fig in sorted(fig_dir.glob("*.png")):
                if fig.name in seen:
                    continue
                seen.add(fig.name)
                shutil.copy2(fig, fig_dst / f"{prefix}_{fig.name}")
        tables = src / "data" / "tables"
        if tables.exists():
            for csv in sorted(tables.glob("*.csv")):
                shutil.copy2(csv, tab_dst / f"{prefix}_{csv.name}")


def export_difficulty_slice(
    source_hf: Path, dest_hf: Path, evaluation_cell: GridPoint
) -> None:
    """Copy/filter difficulty-grid resources for the evaluation cell into dest_hf."""
    tables_src = source_hf / "data" / "tables"
    tables_dst = dest_hf / "data" / "tables"
    figures_dst = dest_hf / "figures"
    diff_src = source_hf / "data" / "difficulty"
    diff_dst = dest_hf / "data" / "difficulty"
    tables_dst.mkdir(parents=True, exist_ok=True)
    figures_dst.mkdir(parents=True, exist_ok=True)
    diff_dst.mkdir(parents=True, exist_ok=True)

    curve = pd.read_csv(tables_src / "difficulty_curve.csv")
    cell = curve[
        (curve["n_steps"] == N_STEPS) & (curve["snr_db"].astype(float) == float(SNR_DB))
    ].copy()
    cell.to_csv(tables_dst / "difficulty_curve_n1500_snr20.csv", index=False)
    # Keep the full curve so fig 08 can mark the star at this evaluation cell.
    shutil.copy2(tables_src / "difficulty_curve.csv", tables_dst / "difficulty_curve.csv")

    for name in (
        "ablation.csv",
        "critical_pairs_binary_hard.csv",
        "headline_operating_point.csv",
        "proper_scores_n1500_clean.csv",
        "ablation_n1500_clean.csv",
    ):
        src = tables_src / name
        if src.exists():
            shutil.copy2(src, tables_dst / name)

    for stem in (
        f"features_n{N_STEPS}_snr{int(SNR_DB)}",
        f"metrics_n{N_STEPS}_snr{int(SNR_DB)}",
    ):
        for path in diff_src.glob(f"{stem}.*"):
            shutil.copy2(path, diff_dst / path.name)

    # Rebuild difficulty figures with the star on N=1500 / SNR=20.
    plot_difficulty_curve(
        curve,
        evaluation_cell,
        fallback_reason="export_fixed_evaluation_cell",
        output_dir=figures_dst,
        dpi=300,
    )
    binary_path = tables_dst / "critical_pairs_binary_hard.csv"
    if binary_path.exists():
        binary = pd.read_csv(binary_path)
        plot_binary_critical_pairs(
            binary,
            evaluation_cell,
            output_dir=figures_dst,
            dpi=300,
        )

    # Refresh ablation figure from the SNR=20 checkpoint when present.
    features_path = diff_dst / f"features_n{N_STEPS}_snr{int(SNR_DB)}.npz"
    if features_path.exists():
        audit = apply_profile(AuditConfig.from_yaml(HF_CONFIG), "paper")
        cell_audit = replace(audit, n_steps=N_STEPS, n_realizations=DIFFICULTY_R)
        x, y = _load_checkpoint_frame(features_path)
        health = diagnose_and_clean(x, cell_audit)
        views = evaluate_views(health.x_clean, y, cell_audit, rf_n_jobs=1)
        write_headline_ablation_artifacts(
            x=health.x_clean,
            y=y,
            views=views,
            audit=cell_audit,
            operating=evaluation_cell,
            tables_dir=tables_dst,
            figures_dir=figures_dst,
            bundle_dir=None,
        )
        differences = pairwise_f1_differences(
            views,
            n_steps=N_STEPS,
            snr_db=SNR_DB,
            n_bootstrap=1000,
            bootstrap_seed=42,
        )
        pd.DataFrame(differences).to_csv(
            tables_dst / "view_f1_differences_n1500_snr20.csv", index=False
        )


def export_hard_frontiers(
    source_hf: Path,
    dest_hf: Path,
    *,
    workers: int,
) -> list[dict[str, Any]]:
    """Rebuild the B3 audit panel from the difficulty-cell cache records."""
    audit = apply_profile(AuditConfig.from_yaml(HF_CONFIG), "paper")
    cell_audit = replace(audit, n_steps=N_STEPS, n_realizations=DIFFICULTY_R)
    generator_config = load_generator_suite_config()
    descriptor_config = DescriptorConfig()
    cache_root = source_hf / "ensemble_cache_difficulty"
    records = _generate_cell_records(
        cell_audit,
        n_steps=N_STEPS,
        snr_db=SNR_DB,
        n_realizations=DIFFICULTY_R,
        cache_root=cache_root,
        generator_config=generator_config,
        descriptor_config=descriptor_config,
        force=False,
    )
    # Persist a local pointer to the source cache fingerprint used.
    cache = versioned_cache_dir(
        cache_root, cell_audit, generator_config, snr_db=SNR_DB
    )
    dest_hf.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        dest_hf / "data" / "source_cache.json",
        {
            "n_steps": N_STEPS,
            "snr_db": SNR_DB,
            "n_realizations": DIFFICULTY_R,
            "source_cache": str(cache),
            "n_records": len(records),
        },
    )
    pipeline = AuditPipeline(cell_audit, lang="en", n_workers=workers)
    pipeline.run(records=records, output_dir=dest_hf, cache_dir=dest_hf / "ensemble_cache")
    return records


def export_information(
    dest_info: Path,
    records: list[dict[str, Any]],
    *,
    workers: int,
) -> None:
    audit = apply_profile(AuditConfig.from_yaml(HF_CONFIG), "paper")
    cell_audit = replace(audit, n_steps=N_STEPS, n_realizations=DIFFICULTY_R)
    pipeline = InformationAuditPipeline(
        cell_audit,
        cache_dir=dest_info / "ensemble_cache_unused",
        lang="en",
        n_workers=workers,
    )
    pipeline.run(dest_info, records=records)


def export_phase_maps(dest_pm: Path, *, workers: int) -> None:
    """Run B5 as a light N×SNR landscape that includes the evaluation cell.

    Keeps all paper regimes. Grid is coarser than the full paper sweep so the
    bundle stays tractable while still showing clean saturation and SNR collapse.
    """
    config = PhaseMapsAuditConfig.from_yaml(PM_CONFIG).with_profile("paper")
    audit = replace(config.audit, n_realizations=DIFFICULTY_R, n_steps=N_STEPS)
    config = replace(
        config,
        audit=audit,
        n_grid=PHASE_N_GRID,
        snr_db_grid=PHASE_SNR_GRID,
    )
    status = dest_pm / "STATUS.md"
    if status.exists():
        status.unlink()
    pipeline = PhaseMapsAuditPipeline(config, lang="en", n_workers=workers)
    pipeline.run(output_dir=dest_pm)


def export_surrogates(dest_surr: Path, *, workers: int) -> None:
    """Run B2 at N=1500 with observational SNR=20 on originals before surrogates."""
    config = SurrogateAuditConfig.from_yaml(SURR_CONFIG).with_profile("paper")
    audit = replace(
        config.audit,
        n_steps=N_STEPS,
        n_realizations=DIFFICULTY_R,
    )
    config = replace(config, audit=audit, snr_db=float(SNR_DB))
    # Clear prior STATUS-only placeholder if present.
    status = dest_surr / "STATUS.md"
    if status.exists():
        status.unlink()
    pipeline = SurrogateAuditPipeline(config, lang="en", n_workers=workers)
    pipeline.run(output_dir=dest_surr)


def export_invariance(dest_inv: Path, *, workers: int) -> None:
    """Run B4 at N=1500 on clean originals (controlled transforms; no cell SNR)."""
    config = InvarianceAuditConfig.from_yaml(INV_CONFIG).with_profile("paper")
    audit = replace(
        config.audit,
        n_steps=N_STEPS,
        n_realizations=DIFFICULTY_R,
    )
    config = replace(config, audit=audit)
    status = dest_inv / "STATUS.md"
    if status.exists():
        status.unlink()
    pipeline = InvarianceAuditPipeline(config, lang="en", n_workers=workers)
    pipeline.run(output_dir=dest_inv)


def main() -> None:
    setup_logging()
    args = parse_args()
    only_flags = [
        args.only_surrogates,
        args.only_invariance,
        args.only_phase_maps,
    ]
    if sum(bool(f) for f in only_flags) > 1:
        raise SystemExit(
            "Use only one of --only-surrogates / --only-invariance / --only-phase-maps"
        )
    if args.only_surrogates:
        args.skip_hard_frontiers = True
        args.skip_information = True
        args.skip_phase_maps = True
        args.skip_surrogates = False
        args.skip_invariance = True
    if args.only_invariance:
        args.skip_hard_frontiers = True
        args.skip_information = True
        args.skip_phase_maps = True
        args.skip_surrogates = True
        args.skip_invariance = False
    if args.only_phase_maps:
        args.skip_hard_frontiers = True
        args.skip_information = True
        args.skip_phase_maps = False
        args.skip_surrogates = True
        args.skip_invariance = True
    workers = default_workers() if args.workers is None else max(1, int(args.workers))
    out = Path(args.output_root)
    source_hf = Path(args.source_hf)
    reports = out / "reports"
    bundle = out / "paper_bundle"
    meta = out / "meta"

    if out.exists():
        logger.info("Refreshing existing tree at %s", out)
    out.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    curve_path = source_hf / "data" / "tables" / "difficulty_curve.csv"
    if not curve_path.exists():
        raise FileNotFoundError(f"Missing difficulty curve at {curve_path}")
    curve = pd.read_csv(curve_path)
    evaluation_cell = _evaluation_cell_from_curve(curve)

    # Drop legacy filename if present from older exports.
    legacy_meta = meta / "operating_point.json"
    if legacy_meta.exists():
        legacy_meta.unlink()

    atomic_write_json(
        meta / "evaluation_cell.json",
        {
            "role": "evaluation_cell",
            "note": (
                "Fixed N×SNR evaluation condition for noisy long-series blocks; "
                "not a difficulty-protocol operating point."
            ),
            "n_steps": N_STEPS,
            "snr_db": SNR_DB,
            "n_realizations_difficulty": DIFFICULTY_R,
            "macro_f1_full_rf_mean": evaluation_cell.macro_f1_mean,
            "macro_f1_full_rf_std": evaluation_cell.macro_f1_std,
            "macro_f1_ci_low": evaluation_cell.ci_low,
            "macro_f1_ci_high": evaluation_cell.ci_high,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_hard_frontiers": str(source_hf),
        },
    )

    dest_hf = reports / "phase2_hard_frontiers"
    dest_info = reports / "phase2_information"
    dest_pm = reports / "phase2_phase_maps"
    dest_surr = reports / "phase2_surrogates"
    dest_inv = reports / "phase2_invariance"

    only_block = args.only_surrogates or args.only_invariance or args.only_phase_maps
    if not only_block:
        logger.info("Exporting difficulty slice N=%d SNR=%s → %s", N_STEPS, SNR_DB, dest_hf)
        export_difficulty_slice(source_hf, dest_hf, evaluation_cell)

    records: list[dict[str, Any]] | None = None
    if not args.skip_hard_frontiers:
        logger.info("Rebuilding B3 hard-frontiers panel from difficulty cache")
        records = export_hard_frontiers(source_hf, dest_hf, workers=workers)
        # Difficulty figures/tables may have been overwritten by AuditPipeline
        # figure numbering; re-apply the difficulty slice on top.
        export_difficulty_slice(source_hf, dest_hf, evaluation_cell)
    elif not only_block:
        logger.info("Skipped B3 panel rebuild (--skip-hard-frontiers)")

    if not args.skip_information:
        if records is None:
            audit = apply_profile(AuditConfig.from_yaml(HF_CONFIG), "paper")
            cell_audit = replace(audit, n_steps=N_STEPS, n_realizations=DIFFICULTY_R)
            records = _generate_cell_records(
                cell_audit,
                n_steps=N_STEPS,
                snr_db=SNR_DB,
                n_realizations=DIFFICULTY_R,
                cache_root=source_hf / "ensemble_cache_difficulty",
                generator_config=load_generator_suite_config(),
                descriptor_config=DescriptorConfig(),
                force=False,
            )
        logger.info("Running B1 information audit on SNR=20 records")
        export_information(dest_info, records, workers=workers)
    elif not only_block:
        _write_status(
            dest_info / "STATUS.md",
            "B1 information — skipped",
            "Re-run without `--skip-information` to compute PID / O-info / Shapley "
            "on the N=1500 SNR=20 dB difficulty-cell records.",
        )

    if not args.skip_phase_maps:
        logger.info(
            "Running B5 phase-maps light grid N=%s SNR=%s R=%d (all paper regimes)",
            list(PHASE_N_GRID),
            ["inf" if s is None else s for s in PHASE_SNR_GRID],
            DIFFICULTY_R,
        )
        export_phase_maps(dest_pm, workers=workers)
    elif not only_block:
        _write_status(
            dest_pm / "STATUS.md",
            "B5 phase maps — skipped",
            "Re-run without `--skip-phase-maps` (or with `--only-phase-maps`) for "
            f"the light landscape N={list(PHASE_N_GRID)} × "
            f"SNR={['inf' if s is None else s for s in PHASE_SNR_GRID]} "
            f"(R={DIFFICULTY_R}, all paper regimes).",
        )

    if not args.skip_surrogates:
        logger.info(
            "Running B2 surrogates N=%d SNR=%s R=%d → %s",
            N_STEPS,
            SNR_DB,
            DIFFICULTY_R,
            dest_surr,
        )
        export_surrogates(dest_surr, workers=workers)
    elif not only_block:
        _write_status(
            dest_surr / "STATUS.md",
            "B2 surrogates — skipped",
            "Re-run without `--skip-surrogates` (or with `--only-surrogates`) to "
            f"compute Shuffled/FT/IAAFT on N={N_STEPS} originals pre-noised at "
            f"SNR={int(SNR_DB)} dB (R={DIFFICULTY_R}).",
        )

    if not args.skip_invariance:
        logger.info(
            "Running B4 invariance N=%d clean R=%d → %s",
            N_STEPS,
            DIFFICULTY_R,
            dest_inv,
        )
        export_invariance(dest_inv, workers=workers)
    elif not only_block:
        _write_status(
            dest_inv / "STATUS.md",
            "B4 invariance — skipped",
            "Re-run without `--skip-invariance` (or with `--only-invariance`) to "
            f"audit controlled transforms on clean N={N_STEPS} series "
            f"(R={DIFFICULTY_R}; no observational SNR).",
        )

    _flat_publish(reports, bundle)
    readme = f"""# N=1500 / SNR=20 dB evaluation cell

Separate output tree for the fixed evaluation cell **N={N_STEPS}**, **SNR={int(SNR_DB)} dB**
(long series under observational noise; not a difficulty-protocol operating point).

Generated (UTC): `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`

## Layout

- `meta/evaluation_cell.json` — fixed evaluation-cell metadata (metrics from the B3 difficulty curve)
- `reports/phase2_hard_frontiers/` — B3 panel + difficulty slice for this cell
- `reports/phase2_information/` — B1 on the same SNR=20 records
- `reports/phase2_phase_maps/` — B5 light landscape N={list(PHASE_N_GRID)} × SNR={['inf' if s is None else s for s in PHASE_SNR_GRID]}
- `reports/phase2_surrogates/` — B2 at N={N_STEPS} with observational SNR={int(SNR_DB)}
- `reports/phase2_invariance/` — B4 at N={N_STEPS} **clean** (controlled transforms)
- `paper_bundle/` — flat PNG + CSV copies with `b*_` prefixes

## Notes

- Difficulty-cell ensembles use R={DIFFICULTY_R} (not the clean-panel R=30).
- B2 applies SNR={int(SNR_DB)} dB to originals before Shuffled/FT/IAAFT (same R).
- B4 keeps clean originals at N={N_STEPS} so `snr_10` remains a controlled probe.
- B5 keeps all paper regimes; grid is coarsened vs the full N×SNR sweep but includes this cell.
"""
    atomic_write_text(out / "README.md", readme)
    logger.info("Done. Bundle root: %s", out)


if __name__ == "__main__":
    main()
