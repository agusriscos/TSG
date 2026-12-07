#!/usr/bin/env python3
"""Run the Group-A Fiedler-identity and matched-cardinality diagnostics.

Reads the cached RQ5 feature matrices under the causal-controls report tree.
Does not touch manuscript TeX, BibTeX or figure PDFs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from tsg.audit.phase_maps import _limit_blas_threads
from tsg.audit.rq5_groupA_diagnostics import run_groupA_diagnostics
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "reports" / "rq5_causal_controls"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory that holds cells/*.npz. Defaults to --output-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    _limit_blas_threads()
    payload = run_groupA_diagnostics(
        args.output_dir,
        cache_dir=args.cache_dir,
    )
    logger.info("identity_holds=%s tables=%s", payload["identity_holds"], payload["tables"])


if __name__ == "__main__":
    main()
