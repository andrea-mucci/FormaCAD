"""Write an unapproved height measurement from opposite registered depth views."""

import argparse
import json
import os
from pathlib import Path

from formacad.data import camera, private_io
from formacad.solvers import end_height


def run(capture, output):
    obs = camera.read_observation(capture)
    result = end_height.measure(obs)
    result.update(camera_sha256=camera.camera_digest(obs), private=True, redistribution="deny")
    private_io.private_output(output)
    (output / "height.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    try:
        run(**vars(parser.parse_args(argv)))
    except Exception:
        raise SystemExit(
            "No result. Check both ends, side views and private destination."
        ) from None
    print("Private plane measurement ready for review. No edit approved.")


if __name__ == "__main__":
    main()
