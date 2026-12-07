#!/usr/bin/env python3
"""Run the RQ3 leakage, off-ceiling, and finite-sample controls.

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

from tsg.audit.rq3_causal_controls import (
    DEFAULT_BUNDLE,
    DEFAULT_OUTPUT,
    N_PERMUTATIONS,
    STABILITY_R,
    RQ3CausalControlPipeline,
    RQ3ControlConfig,
)
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stability-r", type=int, default=STABILITY_R)
    parser.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    config = RQ3ControlConfig(
        bundle_dir=args.bundle_dir,
        output_dir=args.output_dir,
        stability_r=int(args.stability_r),
        n_permutations=int(args.permutations),
        n_workers=max(1, int(args.workers)),
        overwrite_cache=bool(args.overwrite_cache),
    )
    result = RQ3CausalControlPipeline(config).run()
    logger.info("\n%s", result["summary"])


if __name__ == "__main__":
    main()
