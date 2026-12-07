"""Replay the frozen repeat panel with simulated independent readings and false reports."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from formacad.inspect import review_edit
from formacad.data import recapture
from formacad.eval import dimension_screen
from formacad.inspect import edit_measurements
from formacad.models import view_request


def simulated(program, camera, seed):
    """Truth-derived synthetic readings. Never substitute these for instrument evidence."""
    rng = random.Random(seed)
    nominal, kinds = edit_measurements.fields(program)
    packet = edit_measurements.template(program, camera)
    packet.update(
        independent_same_specimen=True,
        observed=kinds,
        measurements_mm={
            key: dict(value=value + rng.uniform(-0.03, 0.03), bound=0.03)
            for key, value in nominal.items()
        },
    )
    packet["record_sha256"] = hashlib.sha256(
        json.dumps(packet, sort_keys=True).encode()
    ).hexdigest()
    return packet


def run(root, policy_path):
    policy = view_request.restore(policy_path, recapture.verify(root))
    rows = {
        key: Counter(attempts=0, camera=0, supplied=0, misleading_record=0)
        for key in ("nominal", "minus_0.04", "minus_0.11", "minus_0.50")
    }
    for index in range(recapture.COUNTS["test"]):
        truth, arms = dimension_screen.observations(root, index, True, policy)
        selected, request = dimension_screen.request(truth, index)
        other = next(name for name in truth["groups"] if name != selected)
        for key, row in rows.items():
            row["attempts"] += 1
            source = deepcopy(truth)
            if key != "nominal":
                source["groups"][other]["diameter"] -= float(key.split("_")[1])
            try:
                preview = review_edit.spatial_proposal(source, request, arms["requested"])
            except ValueError:
                continue
            row["camera"] += 1
            for arm, reference in (("supplied", truth), ("misleading_record", source)):
                packet = simulated(reference, preview["spatial"]["camera_sha256"], 4900000 + index)
                try:
                    checked = review_edit.measured_proposal(preview, packet, 0.10)
                except ValueError:
                    continue
                if checked["approved"] or checked["proposed"] != preview["proposed"]:
                    raise RuntimeError("unexpected approval or change")
                row[arm] += 1
    return dict(stage="with supplied measurements", synthetic=True, previews=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.root, args.policy)
    except Exception:
        raise SystemExit("Replay incomplete. Inspect the release and policy privately.") from None
    print(json.dumps(result, allow_nan=False))
