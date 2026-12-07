"""Measure spatial preview coverage and a known blind spot on frozen visibility pairs."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from formacad.inspect.review_edit import spatial_proposal
from formacad.data import visibility


def probe(program, obs, index):
    name = sorted(program["groups"])[index % len(program["groups"])]
    group = program["groups"][name]
    x, y = group["offsets"][0]
    cx, cy, _ = program["center"]
    request = dict(
        frame="world",
        target_xy_mm=[cx + x, cy + y],
        affected_cuts=1,
        dimension="diameter",
        from_mm=group["diameter"],
        to_mm=group["diameter"] - 0.25,
    )
    expected = deepcopy(program)
    expected["groups"][name]["diameter"] -= 0.25
    # A stale drawing can have the same XY positions and cut types but wrong stock height.
    stale = dict(program, height=program["height"] + 3)
    stale_cut = deepcopy(program)
    # Another pilot differs while the requested dimension stays correct.
    other = next(key for key in stale_cut["groups"] if key != name)
    stale_cut["groups"][other]["diameter"] -= 2
    shifted = dict(obs, center_mm=obs["center_mm"] + [8, 0, 0])
    result = Counter(
        attempts=1,
        correct=0,
        wrong=0,
        refused=0,
        shift_preview=0,
        stale_height_preview=0,
        stale_other_cut_preview=0,
    )
    for arm, source, camera in (
        ("intended", program, obs),
        ("shift_preview", program, shifted),
        ("stale_height_preview", stale, obs),
        ("stale_other_cut_preview", stale_cut, obs),
    ):
        try:
            preview = spatial_proposal(source, request, camera, legacy=True)
        except ValueError:
            if arm == "intended":
                result["refused"] += 1
            continue
        if arm == "intended":
            result["correct" if preview["proposed"] == expected else "wrong"] += 1
        else:
            result[arm] += 1
    return result


def run(root):
    visibility.verify(root)
    result = {arm: Counter() for arm in visibility.ARMS}
    for i in range(visibility.COUNTS["test"]):
        program, arms = visibility.load(root, "test", i)
        for arm, obs in arms.items():
            result[arm].update(probe(program, obs, i))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    try:
        result = run(parser.parse_args().root)
    except Exception:
        raise SystemExit("Incomplete probe. Check the frozen release privately.") from None
    print(json.dumps(result))
