"""Locate candidate cuts for manual review. No geometry export or automatic targeting."""

import argparse
import json
import os
from pathlib import Path

from formacad.data.camera import read_observation
from formacad.models.cut_runtime import inspect as inspect, label as label, load
from formacad.data.private_io import private_output


def run(observation, weights, release_digest, seeds, output, additional_release_digest=None):
    digests = [release_digest.read_text().strip()]
    if additional_release_digest is not None:
        digests.append(additional_release_digest.read_text().strip())
    nets, _ = load(weights, seeds, *digests)
    result = inspect(read_observation(observation), nets)
    private_output(output)
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return dict(decision="ask", approved=False)


def main(argv=None):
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
        result = run(**vars(parser.parse_args(argv)))
    except Exception:
        raise SystemExit(
            "Check the six-view capture, local fits, release digest and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
