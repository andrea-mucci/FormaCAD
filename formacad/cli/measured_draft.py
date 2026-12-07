"""Ask for missing axial measurements or export a private draft for manual review."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from formacad.data import opposing
from formacad.inspect import alignment, uncertainty
from formacad.kernel import axial_program
from formacad.data.private_io import private_output, read_unique as _read
from formacad.solvers.measured_stock import predict_solver


def read_observation(path):
    camera = {"center_mm", "pitch_mm", "depth_mm", "mask"}
    back = {"negative_depth_mm", "negative_mask"}
    allowed = camera | back | {"normals", "points_mm"}
    with Path(path).open("rb") as stream:
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            names = {e.filename for e in entries}
            if (
                len(names) != len(entries)
                or names - {key + ".npy" for key in allowed}
                or sum(e.file_size for e in entries) > 2**20
            ):
                raise ValueError("unexpected observation fields or size")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            obs = {key: arrays[key] for key in camera | back if key in arrays}
    opposing.validate_observation(obs)
    return obs


def run(observation, calibration, output, reply=None, local_frame=False):
    obs = read_observation(observation)
    views = 6 if "negative_mask" in obs else 3
    record = _read(calibration)
    if record["views"] != views:
        raise ValueError("wrong calibration for camera")
    check = alignment.screen(obs)
    blocked = check["status"] not in {"consistent", "unavailable_three_views"}
    try:
        prediction = None if blocked else predict_solver(obs)
    except (ValueError, np.linalg.LinAlgError):
        prediction = None
    fitted = uncertainty.assess(record["calibration"], prediction)
    if blocked:
        fitted["questions"] = ["Can you realign the cameras and repeat all six views?"]
    review = dict(
        fitted,
        alignment=check,
        stage="after solver",
        views=views,
        target=record["calibration"]["coverage"],
        scope="Inspect the stock, placement and centered cut manually. Only upright single-bore boxes and cylinders are supported.",
    )
    # Hash parsed values, so reformatting a local file does not invalidate review.
    # Bind even unused calibration metadata and all rays, including off-target ones.
    binding = dict(
        schema="formacad.measured-review.v1",
        camera=opposing.camera_digest(obs),
        calibration=record,
        local_frame=local_frame,
        proposal=review,
    )
    encoded = json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    preview = hashlib.sha256(encoded).hexdigest() if prediction is not None else None
    review["preview_sha256"] = preview
    if reply is not None:
        answer = _read(reply)
        if (
            prediction is None
            or not isinstance(answer, dict)
            or set(answer) != {"solid", "through", "measurements_mm", "preview_sha256"}
            or answer["preview_sha256"] != preview
            or answer["solid"] != prediction["solid"]
            or answer["through"] is not prediction["through"]
            or not isinstance(answer["measurements_mm"], dict)
        ):
            raise ValueError(
                "confirm the current private preview, stock and cut before supplying dimensions"
            )
        updated = uncertainty.assess(record["calibration"], prediction, answer["measurements_mm"])
        review = dict(
            review,
            **updated,
            stage="with supplied measurements" if answer["measurements_mm"] else "after solver",
            original_fit=fitted,
            supply_assumption="Supplied dimensions and linked values are taken as exact for this draft. Their point intervals have no calibrated guarantee.",
        )
    if local_frame:
        review = uncertainty.local_frame(review)
    else:
        review["frame"] = "capture"
    review["topology_confirmed"] = reply is not None
    if reply is not None:
        review["questions"] = review["questions"][1:]
    if review["decision"] == "review" and reply is None:
        review["decision"] = "ask"
    output = Path(output)
    private_output(output)
    exported = review["decision"] == "review"
    if exported:
        axial_program.export(review["program"], output / "draft")
    review["step_round_trip_checked"] = exported
    (output / "review.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")
    return {
        key: review[key]
        for key in (
            "stage",
            "alignment",
            "frame",
            "topology_confirmed",
            "decision",
            "review_required",
            "approved",
            "questions",
            "step_round_trip_checked",
        )
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument(
        "calibration", type=Path, help="Trusted local solver calibration for this camera"
    )
    parser.add_argument("output", type=Path, help="Fresh directory outside version control")
    parser.add_argument(
        "--reply",
        type=Path,
        help="Current private preview digest, confirmed stock, cut and dimension replies as JSON",
    )
    parser.add_argument(
        "--local-frame",
        action="store_true",
        help="Standalone part only. Discard capture placement and put the stock midpoint at the origin.",
    )
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        result = run(**vars(args))
    except Exception:
        raise SystemExit(
            "Check camera, calibration, confirmed measurements and fresh destination. Discard incomplete exports."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
