#!/usr/bin/env python3
"""Finite-sample BROJA controls for RQ2.

The primary N=1500 / SNR=20 dB / R=20 bundle is read and never rewritten.
"""

from __future__ import annotations

import os

for _thread_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_key, "1")

import argparse
import logging
from pathlib import Path

from tsg.audit.rq2_broja_controls import (
    DEFAULT_BUNDLE,
    DEFAULT_OUTPUT,
    DEFAULT_RQ3_CACHE,
    N_PERMUTATIONS,
    RQ2BrojaControlPipeline,
    RQ2ControlConfig,
    STABILITY_R,
)
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rq3-cache", type=Path, default=DEFAULT_RQ3_CACHE)
    parser.add_argument("--stability-r", type=int, default=STABILITY_R)
    parser.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("all", "lock", "panel", "permute"),
        default="all",
        help="lock stops after the Table S4 check; panel stops after the R=60 matrix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    config = RQ2ControlConfig(
        bundle_dir=args.bundle_dir,
        output_dir=args.output_dir,
        rq3_cache_dir=args.rq3_cache,
        stability_r=int(args.stability_r),
        n_permutations=int(args.permutations),
        n_workers=max(1, int(args.workers)),
        overwrite_cache=bool(args.overwrite_cache),
    )
    stage = "all" if args.stage == "permute" else str(args.stage)
    result = RQ2BrojaControlPipeline(config).run(stage=stage)
    if "lock_max_abs_error" in result and stage == "lock":
        logger.info("Lock max |error| = %.3e bits", result["lock_max_abs_error"])


if __name__ == "__main__":
    main()
