"""Aggregate-only paired screening on historical visibility or fresh recapture designs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from formacad.inspect.review_edit import spatial_proposal
from formacad.data import recapture, visibility
from formacad.inspect import cut_dimensions
from formacad.kernel import compound_stock
from formacad.models import cut_recognition


def request(program, index):
    name = sorted(program["groups"])[index % len(program["groups"])]
    group = program["groups"][name]
    x, y = group["offsets"][0]
    cx, cy, _ = program["center"]
    change = dict(
        frame="world",
        target_xy_mm=[cx + x, cy + y],
        affected_cuts=1,
        dimension="diameter",
        from_mm=group["diameter"],
        to_mm=group["diameter"] - 0.25,
    )
    return name, change


def challenges(program, selected):
    yield "nominal", program
    groups = program["groups"]
    # Same first non-target pilot as the historical stress test.
    other = next(key for key in groups if key != selected)
    for delta in (-2, -0.5):
        stale = deepcopy(program)
        stale["groups"][other]["diameter"] += delta
        yield f"other_pilot_{delta}", compound_stock.validate(stale)
    # One eligible occurrence per design. Keep the edit request valid and unchanged.
    for label, field, delta in (
        ("blind_depth", "depth", 1),
        ("shoulder_diameter", "counterbore.diameter", -2),
        ("shoulder_depth", "counterbore.depth", -1),
    ):
        for name in sorted(groups):
            stale = deepcopy(program)
            target = stale["groups"][name]
            if "." in field:
                target = target["counterbore"]
            key = field.split(".")[-1]
            if target is not None and target[key] != "through":
                target[key] += delta
                yield label, compound_stock.validate(stale)
                break


def record_errors(program, obs, legacy_preview, errors):
    """Before comparison to nominal dimensions. Keep failed fits in the design count."""
    tokens, xy = cut_recognition.located_regions(obs)
    try:
        estimates = cut_dimensions.measure(obs, xy, tokens, cut_recognition.solve(tokens)[0])
    except ValueError:
        return 0
    for match, values in zip(legacy_preview["spatial"]["matches"], estimates, strict=True):
        group = program["groups"][match["group"]]
        for key, value in values.items():
            target = group["counterbore"] if "." in key else group
            errors[key].append(abs(value - target[key.split(".")[-1]]))
    return 1


def observations(root, index, fresh, policy=None):
    if not fresh:
        return visibility.load(root, "test", index)
    program, (initial, top, bottom) = recapture.load(root, "test", index)
    if policy is not None:
        from formacad.models import view_request

        net, state = policy
        action = view_request.decide(view_request.evidence(initial), net, state["threshold"])
        return program, {"requested": (initial, top, bottom)[action]}
    # Fixed intervention, independent of learned view choice. Replace both axial images.
    both = recapture.replace_view(
        top, "negative_", bottom["negative_depth_mm"][2], bottom["negative_mask"][2]
    )
    return program, {"initial": initial, "both_repeated": both}


def run(root, *, fresh=False, policy_path=None):
    release = recapture if fresh else visibility
    digest = release.verify(root)
    policy = None
    arms_to_score = ("initial", "both_repeated") if fresh else visibility.ARMS
    if policy_path is not None:
        from formacad.models import view_request

        if not fresh:
            raise ValueError("the request policy needs the recapture panel")
        policy = view_request.restore(policy_path, digest)
        arms_to_score = ("requested",)
    reports = {}
    for arm in arms_to_score:
        rows = defaultdict(lambda: Counter(attempts=0, legacy=0, screened=0))
        errors = defaultdict(list)
        complete = 0
        for i in range(release.COUNTS["test"]):
            program, arms = observations(root, i, fresh, policy)
            obs = arms[arm]
            selected, change = request(program, i)
            for case, source in challenges(program, selected):
                expected = deepcopy(source)
                expected["groups"][selected]["diameter"] -= 0.25
                compound_stock.validate(expected)
                rows[case]["attempts"] += 1
                for mode in ("legacy", "screened"):
                    try:
                        preview = spatial_proposal(source, change, obs, legacy=mode == "legacy")
                    except ValueError:
                        continue
                    if preview["proposed"] != expected or preview["approved"]:
                        raise ValueError("unexpected preview")
                    rows[case][mode] += 1
                    if mode == "legacy" and case == "nominal":
                        complete += record_errors(program, obs, preview, errors)
        reports[arm] = dict(
            previews=dict(rows),
            complete_before_dimension_comparison=complete,
            after_solver_available_fields={
                k: dict(n=len(v), mae_mm=float(np.mean(v))) for k, v in errors.items()
            },
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--recapture", action="store_true", help="Use the frozen repeat-axial release"
    )
    parser.add_argument(
        "--policy", type=Path, help="Score only views chosen by this frozen request policy"
    )
    args = parser.parse_args()
    try:
        result = run(args.root, fresh=args.recapture, policy_path=args.policy)
    except Exception:
        raise SystemExit(
            "Incomplete diagnostic. Check the frozen release and runtime privately."
        ) from None
    print(json.dumps(result, allow_nan=False))
