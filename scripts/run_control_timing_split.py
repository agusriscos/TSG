#!/usr/bin/env python3
"""Construction versus descriptor timing. Run with the machine otherwise idle."""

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
from tsg.audit.control_timing_split import TimingSplitConfig, TimingSplitControl
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the isolated timing split."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root() / "outputs" / "controls_final" / "timing_split",
    )
    args = parser.parse_args()
    logger.info("Timing split -> %s", args.output_dir)
    TimingSplitControl(TimingSplitConfig(output_dir=args.output_dir)).run()


if __name__ == "__main__":
    main()
