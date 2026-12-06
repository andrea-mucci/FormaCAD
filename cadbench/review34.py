"""Check Gen-33 alternatives before promoting a topology change. Use trusted local runs."""

import argparse
import os
from pathlib import Path

from . import repair29, sections23
from .generate28 import read
from .tools34 import digest, encode, save


def candidate(folder):
    decision = read(folder / "decision.json")
    if decision["candidate"] is None:
        return None
    path = folder / "part.step"
    tunnels = sections23.genus(repair29.reopen(path))
    if tunnels != decision["tunnels"]:
        raise ValueError("recorded tunnel count disagrees with reopened STEP")
    return dict(
        tunnels=tunnels, step_sha256=digest(path), recipe_sha256=digest(folder / "recipe.json")
    )


def choose(options, expected=None):
    if expected is not None and (type(expected) is not int or expected < 0):
        raise ValueError("expected a nonnegative tunnel count")
    viable = {k: v["tunnels"] for k, v in options.items() if v is not None}
    if not viable:
        return None, "request_more_observations"
    if expected is None and len(set(viable.values())) > 1:
        return None, "confirm_tunnel_count"
    for key in ("extended", "original"):
        if key in viable and (expected is None or viable[key] == expected):
            return key, "inspect_dimensions"
    return None, "request_more_observations"


def review(folder, expected=None):
    options = {key: candidate(folder / key) for key in ("original", "extended")}
    selected, action = choose(options, expected)
    return dict(
        schema="formacad.review34.v1",
        options=options,
        expected=expected,
        selected=selected,
        action=action,
        review_required=True,
    )


def replay(folders):
    totals = dict(
        projects=0,
        conflicts=0,
        regressions=0,
        flagged_regressions=0,
        flagged_improvements=0,
        selected=0,
        matching=0,
    )
    seen = set()
    for folder in folders:
        decision = review(folder)
        # Score only after deciding. No reference or project label enters the gate.
        row = read(folder / "score.json")
        if row["project"] in seen:
            raise ValueError("duplicate evaluation project")
        seen.add(row["project"])
        totals["projects"] += 1
        a, b = row["original"], row["extended"]
        if any(bool(row[k]) != bool(v) for k, v in decision["options"].items()):
            raise ValueError("stale score availability")
        lost = bool(a and b and a["same_genus"] and not b["same_genus"])
        totals["regressions"] += int(lost)
        if decision["action"] == "confirm_tunnel_count":
            totals["conflicts"] += 1
            totals["flagged_regressions"] += int(lost)
            totals["flagged_improvements"] += int(not a["same_genus"] and b["same_genus"])
        if key := decision["selected"]:
            totals["selected"] += 1
            totals["matching"] += int(row[key]["same_genus"])
    if not seen:
        raise ValueError("empty evaluation")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--tunnels", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.replay and args.tunnels is None:
        result = replay(args.folders)
    elif not args.replay and len(args.folders) == 1:
        result = review(args.folders[0], args.tunnels)
    else:
        parser.error("review one case or replay scored cases without reference counts")
    save(args.output, result)
    print(encode(result))


if __name__ == "__main__":
    main()
