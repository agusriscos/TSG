#!/usr/bin/env python3
"""Paired OOF bootstrap. Asserts the N=1500 matrix is the 20 dB primary panel."""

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
from tsg.audit.control_oof_bootstrap import OofBootstrapConfig, OofPairedBootstrap
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the paired OOF bootstrap."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root() / "outputs" / "controls_final" / "oof_bootstrap",
    )
    args = parser.parse_args()
    logger.info("Paired OOF bootstrap -> %s", args.output_dir)
    OofPairedBootstrap(OofBootstrapConfig(output_dir=args.output_dir)).run()


if __name__ == "__main__":
    main()
