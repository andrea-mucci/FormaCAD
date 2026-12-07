"""Preview one explicit dimension change and bind a reviewed export to that preview."""

import argparse
import json
import os
from pathlib import Path

from formacad.inspect.review_edit import (
    adapter as adapter,
    bind as bind,
    check_reply as check_reply,
    measured_proposal as measured_proposal,
    propose as propose,
    read as read,
    run,
    spatial_proposal as spatial_proposal,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "request", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--observation", type=Path, help="Six registered views for a world XY request"
    )
    parser.add_argument("--initial", type=Path, help="Original six views before a replacement")
    parser.add_argument("--fixture", type=Path, help="Survey and marker readings for both captures")
    parser.add_argument("--repeat-side", choices=("positive", "negative"), help="Repeated Z view")
    parser.add_argument("--record", type=Path, help="Original private instrument record")
    parser.add_argument("--measurements", type=Path, help="Independent compound source readings")
    parser.add_argument(
        "--source-tolerance-mm",
        type=float,
        help="Maximum absolute discrepancy including supplied bounds for every source field",
    )
    parser.add_argument("--reply", type=Path)
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args(argv)))
    except Exception:
        raise SystemExit(
            "No reviewed bundle published. Check program, target, linked cuts, camera agreement, cut dimensions, independent evidence, confirmation and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
