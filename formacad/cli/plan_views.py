"""Allocate a fixed repeat budget across a batch, or check one replacement against that plan."""

import argparse
import json
from pathlib import Path

from formacad.cli.measured_draft import read_observation
from formacad.data.opposing import camera_digest
from formacad.data.private_io import read_unique
from formacad.inspect import fiducials
from formacad.models import view_request


def plan(paths, budget, index=None, replacement=None, fixture=None):
    if not paths or (index is None) != (replacement is None) or (fixture and not replacement):
        raise ValueError("incomplete request")
    selected = None
    signals = []
    seen = set()
    for position, path in enumerate(paths, start=1):
        obs = read_observation(path)
        key = camera_digest(obs)
        if key in seen:
            raise ValueError("duplicate capture")
        seen.add(key)
        signals.append(view_request.evidence(obs))
        if position == index:
            selected = obs
    actions = view_request.upper_first(signals, budget)
    if index is None:
        return dict(
            approved=False,
            manual_review_required=True,
            actions=[view_request.ACTIONS[action] for action in actions],
        )
    if selected is None or not actions[index - 1]:
        raise ValueError("no repeat for this observation")
    return fiducials.screen(
        selected,
        read_observation(replacement),
        actions[index - 1],
        read_unique(fixture) if fixture else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--index", type=int, help="One-based position to check")
    parser.add_argument("--replacement", type=Path)
    parser.add_argument("--fixture", type=Path)
    try:
        print(json.dumps(plan(**vars(parser.parse_args())), allow_nan=False))
    except Exception:
        parser.exit(1, "No plan. Check the batch, budget and replacement evidence.\n")
