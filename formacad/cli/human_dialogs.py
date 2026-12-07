"""Collect independent evaluation dialogues privately. Print only aggregate counts."""

import argparse
import json
from pathlib import Path

from formacad.data import human_dialogs as panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "blind", "validate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            panel.prepare(args.root)
        elif args.action == "blind":
            panel.blind(args.root)
        else:
            print(json.dumps(panel.checked(args.root)[1]))
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        parser.error(
            "private panel incomplete or invalid, check instructions and original assignments"
        )


if __name__ == "__main__":
    main()
