"""Experimental local two-turn box edit. See DIALOG_REVIEW.md before use."""

import argparse
import json
import os
from pathlib import Path

from formacad.inspect import dialog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    start = commands.add_parser("start", help="Bind a first turn and supplied delta to the source")
    start.set_defaults(run=dialog.start)
    for name in ("source", "first", "output"):
        start.add_argument(name, type=Path)
    review = commands.add_parser(
        "review", help="Preview or separately request a reviewed STEP copy"
    )
    review.set_defaults(run=dialog.review)
    for name in ("source", "pending", "second", "checkpoint", "output"):
        review.add_argument(name, type=Path)
    review.add_argument("--reply", type=Path)
    args = vars(parser.parse_args(argv))
    run = args.pop("run")
    os.umask(0o077)
    try:
        result = run(**args)
    except Exception:
        raise SystemExit(
            "No bundle published. Check the source, both turns, checkpoint, review reply "
            "and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
