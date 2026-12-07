#!/usr/bin/env python3
"""27-state BROJA atom table. Does not rewrite decision.json."""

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

from tsg.audit.control_broja_27state import Broja27Config, Broja27StateControl
from tsg.audit.control_common import repo_root
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the 27-state BROJA control."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root() / "outputs" / "controls_final" / "broja_27state",
    )
    args = parser.parse_args()
    logger.info("27-state BROJA control -> %s", args.output_dir)
    Broja27StateControl(Broja27Config(output_dir=args.output_dir)).run()


if __name__ == "__main__":
    main()
