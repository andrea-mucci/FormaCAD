"""Diagnostic replay of batch acquisition through reviewed compound STEP export."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.inspect import review_edit
from formacad.data import occlusion, opposing
from formacad.data.private_io import private_output, read_unique
from formacad.eval import dimension_screen, supplied_edit
from formacad.inspect import fiducials
from formacad.models import view_request


def markers(index, first, second, moving):
    points = 90 * fiducials.CORNERS
    observed = occlusion.move(points, occlusion.START + index) if moving else points
    readings = np.stack([points, points, observed]) + first["center_mm"]
    readings += np.random.default_rng([499, index]).normal(0, 0.03, readings.shape)
    return dict(
        schema=fiducials.SCHEMA,
        initial_sha256=opposing.camera_digest(first),
        replacement_sha256=opposing.camera_digest(second),
        **dict(zip(fiducials.FIELDS, readings.tolist(), strict=True)),
    )


def trial(root, index, source, views, action, moving):
    def save(key, value):
        path = root / key
        path.write_text(json.dumps(value, allow_nan=False))
        return path

    camera = views[action]
    options = {}
    if action:
        record = markers(index, views[0], camera, moving)
        if fiducials.screen(views[0], camera, action, record)["decision"] != "review":
            return "replacement_refused"
        np.savez(root / "initial.npz", **views[0])
        options.update(
            initial=root / "initial.npz",
            fixture=save("fixture", record),
            repeat_side="positive" if action == 1 else "negative",
        )
    np.savez(root / "camera.npz", **camera)
    selected, change = dimension_screen.request(source, index)
    packet = supplied_edit.simulated(source, opposing.camera_digest(camera), index + 4990000)
    instrument = save("simulated", packet["measurements_mm"])
    packet["record_sha256"] = hashlib.sha256(instrument.read_bytes()).hexdigest()
    options.update(
        source=save("source", source),
        request=save("change", change),
        observation=root / "camera.npz",
        measurements=save("packet", packet),
        record=instrument,
        source_tolerance_mm=0.10,
    )
    try:
        review_edit.run(output=root / "preview", **options)
    except ValueError:
        return "preview_refused"
    proposal = read_unique(root / "preview/review/preview.json")
    expected = deepcopy(source)
    expected["groups"][selected]["diameter"] -= 0.25
    if (
        proposal["request"]["field"] != f"groups.{selected}.diameter"
        or proposal["approved"]
        or proposal["proposed"] != expected
    ):
        return "incorrect_preview"
    reply = save("reply", dict(preview_sha256=proposal["preview_sha256"], export_for_review=True))
    result = review_edit.run(output=root / "export", reply=reply, **options)
    if result["approved"] or not result["exported_for_review"]:
        raise RuntimeError("unexpected export status")
    return "reopened"


def run(panel, output):
    private_output(output)
    occlusion.verify(panel)
    signals = [
        view_request.evidence(occlusion.load(panel, i)[1]["clear"][0])
        for i in range(occlusion.COUNT)
    ]
    actions = view_request.upper_first(signals, 75)
    counts = {arm: Counter() for arm in occlusion.CONDITIONS}
    for index, action in enumerate(actions):
        source, arms = occlusion.load(panel, index)
        # All four initial captures are identical. Export these once and count them in each arm.
        for arm in occlusion.CONDITIONS if action else ("clear",):
            with TemporaryDirectory(dir=output) as temp:
                status = trial(
                    Path(temp), index, source, arms[arm], action, arm in ("motion", "both")
                )
            for condition in (arm,) if action else occlusion.CONDITIONS:
                counts[condition][status] += 1
    summary = dict(
        synthetic=True,
        attempts_per_arm=len(actions),
        repeats=sum(map(bool, actions)),
        counts=counts,
    )
    (output / "summary.json").write_text(json.dumps(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(json.dumps(run(args.panel, args.output)))
    except Exception:
        parser.exit(1, "Incomplete review replay. Check private inputs and fresh destination.\n")
