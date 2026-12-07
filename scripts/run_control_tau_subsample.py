#!/usr/bin/env python3
"""Sampling-stride control for Lorenz and Rössler. Does not touch primary caches."""

from __future__ import annotations

import os

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"

import argparse
import logging
from pathlib import Path

from tsg.audit.control_common import repo_root
from tsg.audit.control_tau_subsample import TauSubsampleConfig, TauSubsampleControl
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the stride control."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root() / "outputs" / "controls_final" / "tau_subsample",
    )
    args = parser.parse_args()
    logger.info("Tau subsample control -> %s", args.output_dir)
    TauSubsampleControl(TauSubsampleConfig(output_dir=args.output_dir)).run()


if __name__ == "__main__":
    main()
