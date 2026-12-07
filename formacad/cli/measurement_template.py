"""Create an empty private record for independent measurements of a compound source."""

import argparse
import json
import os
from pathlib import Path

from formacad.cli.measured_draft import read_observation
from formacad.data.opposing import camera_digest
from formacad.data.private_io import private_output, read_unique
from formacad.inspect.edit_measurements import template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "observation", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        obs = read_observation(args.observation)
        if "negative_mask" not in obs:
            raise ValueError("six views required")
        camera = camera_digest(obs)
        packet = template(read_unique(args.source), camera)
        private_output(args.output)
        (args.output / "measurements.json").write_text(json.dumps(packet, indent=2) + "\n")
    except Exception:
        raise SystemExit("Check the compound source, six views and fresh private output.") from None


if __name__ == "__main__":
    main()
