"""Locate candidate cuts for manual review. No geometry export or automatic targeting."""

import argparse
import json
import os
from pathlib import Path

from formacad.cli.measured_draft import read_observation
from formacad.models import cut_recognition
from formacad.data.private_io import private_output


def label(value):
    return dict(through=bool(value & 1), counterbore=bool(value & 2))


def inspect(obs, nets):
    if not nets:
        raise ValueError("expected at least one local fit")
    tokens, xy = cut_recognition.located_regions(obs)
    result = dict(
        approved=False,
        decision="ask",
        regions=[],
        registration_checked=False,
        scope="Upright two or three cut stock only. Verify camera alignment, locations, cut types and dimensions independently. Never use list position as an edit target.",
    )
    if len(tokens) not in (2, 3):
        result["reason"] = (
            "Unsupported detected region count. Inspect the source or supply a program."
        )
        return result
    solver = cut_recognition.solve(tokens)[0]
    predictions = [cut_recognition.predict(net, tokens)[0] for net in nets]
    for i, center in enumerate(xy):
        result["regions"].append(
            dict(
                observed_center_xy_mm=center.tolist(),
                depth_rule=label(solver[i]),
                raw_network=[label(row[i]) for row in predictions],
                disagreement=any(row[i] != solver[i] for row in predictions),
            )
        )
    return result


def run(observation, weights, release_digest, seeds, output, additional_release_digest=None):
    digest = release_digest.read_text().strip()
    if additional_release_digest is not None:
        digest += ":" + additional_release_digest.read_text().strip()
    nets = [cut_recognition.restore(weights / f"{seed}.pt", seed, digest)[0] for seed in seeds]
    result = inspect(read_observation(observation), nets)
    private_output(output)
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return dict(decision="ask", approved=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("observation", "weights", "release_digest", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--additional-release-digest",
        type=Path,
        help="Second manifest.sha256 for the expanded visibility fits",
    )
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "Check the six-view capture, local fits, release digest and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
