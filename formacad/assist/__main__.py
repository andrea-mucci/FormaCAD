"""Create a private, unapproved design preview from an M1 request."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from .client import Blocked, Client, VENDORS, private
from .loop import failed, solve
from formacad.verify.step import preview


def write(folder, attempts):
    state = attempts[-1]

    def save(name, data):
        (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    if state["document"] is not None:
        save("design.fdl.json", state["document"])
    if state["passed"]:
        try:
            preview(state["shapes"], folder)
            state["exported"] = True
        except Exception as exc:
            state["errors"].append(failed("STEP", exc))
            state["passed"] = False
    save("assumptions.json", state["assumptions"])
    save(
        "checks.json",
        [{k: v for k, v in a.items() if k not in ("shapes", "document")} for a in attempts],
    )
    return state["exported"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("--vendor", choices=VENDORS, default="google")
    parser.add_argument("--document", type=Path, help="local response replay without an API call")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        home = private(args.output or os.environ["FORMACAD_M1_HOME"])
        if args.document:

            def client(request, messages):
                return args.document.read_text(), {"cost": 0}
        else:
            client = Client(args.vendor)
        attempts = solve(client, args.request, repairs=0 if args.document else 3)
        destination = Path(tempfile.mkdtemp(prefix="review-", dir=home))
        success = write(destination, attempts)
    except (KeyError, Blocked, OSError, ValueError):
        parser.error("Check private M1 workspace, input, consent, budget and vendor access.")
    print("Review required. No approval. Files in", destination)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
