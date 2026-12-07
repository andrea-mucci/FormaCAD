"""Recommend an axial retake or manual review for upright two- or three-cut stock."""

import argparse
import json
from pathlib import Path

from formacad.cli.measured_draft import read_observation
from formacad.models import view_request
from formacad.inspect.alignment import repeat_screen


def recommend(obs, weights, release_digest, replacement=None):
    net, state = view_request.restore(weights, release_digest.read_text().strip())
    action = view_request.decide(view_request.evidence(obs), net, state["threshold"])
    if replacement is not None:
        return repeat_screen(obs, replacement, action)
    return dict(
        action=view_request.ACTIONS[action],
        approved=False,
        manual_review_required=True,
        scope="Simulated upright two- or three-cut stock. Keep the camera frame fixed. Check registration, dimensions and targets independently.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("observation", "weights", "release_digest"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--replacement",
        type=Path,
        help="Check a second six-view archive with only the requested image replaced",
    )
    args = parser.parse_args()
    try:
        result = recommend(
            read_observation(args.observation),
            args.weights,
            args.release_digest,
            read_observation(args.replacement) if args.replacement else None,
        )
    except Exception:
        raise SystemExit("No recommendation. Verify the six views and bound local fit.") from None
    print(json.dumps(result))
