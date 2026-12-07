#!/usr/bin/env python3
"""Pure factor-2 decimation control. Does not touch primary caches."""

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
from tsg.audit.control_pure_decimation import PureDecimationConfig, PureDecimationControl
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the pure-decimation control."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root() / "outputs" / "controls_final" / "pure_decimation",
    )
    args = parser.parse_args()
    logger.info("Pure decimation control -> %s", args.output_dir)
    PureDecimationControl(PureDecimationConfig(output_dir=args.output_dir)).run()


if __name__ == "__main__":
    main()
