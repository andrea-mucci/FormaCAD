"""Prepare and check private physical evidence. Only aggregate counts leave the panel."""

import argparse
import json
import os
from pathlib import Path
import warnings

from formacad.data import specimens


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid private panel arguments. See --help.\n")


def main(argv=None):
    os.umask(0o077)
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    for command in ("prepare", "register", "seal", "check"):
        sub = commands.add_parser(command)
        sub.add_argument("root", type=Path)
        if command == "prepare":
            sub.add_argument("--count", type=int, default=12)
            sub.add_argument("--confirmation", action="store_true")
        else:
            sub.add_argument("--pilot", type=Path)
            sub.add_argument("--plan", type=Path)
    args = parser.parse_args(argv)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            if args.action == "prepare":
                specimens.prepare(args.root, args.count, confirmation=args.confirmation)
                summary = dict(blank=args.count)
            else:
                kwargs = dict(prior=args.pilot, plan=args.plan)
                if args.action == "register":
                    summary = dict(enrolled=specimens.register(args.root, **kwargs))
                else:
                    read = specimens.seal_panel if args.action == "seal" else specimens.load_panel
                    rows = read(args.root, **kwargs)
                    summary = dict(
                        enrolled=len(rows),
                        height=sum(r["height_mm"] is not None for r in rows),
                        interior=sum(r["interior"] is not None for r in rows),
                        captures={
                            k: sum(r["captures"][k] is not None for r in rows)
                            for k in specimens.CONDITIONS
                        },
                    )
        print(json.dumps(summary))
    except Exception:
        parser.exit(1, "Physical panel refused. Check the private kit and protocol locally.\n")


if __name__ == "__main__":
    main()
