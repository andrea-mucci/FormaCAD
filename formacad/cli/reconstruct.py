"""Fit six registered views, preview a signed edit and optionally reopen both STEP drafts."""

import argparse
import json
import os
from pathlib import Path

from formacad.inspect.reconstruct import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("request", type=Path, help="JSON with field and signed delta_mm")
    parser.add_argument("output", type=Path, help="fresh private directory")
    parser.add_argument("--reply", type=Path, help="confirmation bound to a reviewed preview")
    parser.add_argument(
        "--height-evidence",
        type=Path,
        help="check and bind an independent source height before review",
    )
    parser.add_argument(
        "--interior-evidence",
        type=Path,
        help="check and bind independent feature counts before review",
    )
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        status = run(**vars(args))
    except Exception:
        raise SystemExit(
            "No reviewed export. Check camera coverage, supported geometry, edit, confirmation and destination locally."
        ) from None
    print(json.dumps(status))


if __name__ == "__main__":
    main()
