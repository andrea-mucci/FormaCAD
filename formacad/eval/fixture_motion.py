"""Forced retakes under paired camera motion, part slip and tracker errors."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import compound_examples, occlusion, opposing, recapture, visibility
from formacad.data.mesh_io import depth_views
from formacad.eval import layout_transfer, repeat_motion
from formacad.eval.bench_v1 import sensor
from formacad.inspect import fiducials
from formacad.kernel import compound_stock
from formacad.kernel.section_loft import tessellate

START = 4950000
COUNT = 128
FROZEN = "051a6c88514784c2e811243e0d0258b10264b05de471f3edf36574d116927c42"
ARMS = (
    "aligned",
    "persistent",
    "shift",
    "yaw",
    "common_shift",
    "common_yaw",
    "slip",
    "biased_survey",
    "noisy_tracker",
    "small_shift",
)


def panel():
    # repeat_motion.panel checks its own draws against the three prior releases.
    prior = {compound_examples.identity(p) for p in repeat_motion.panel()}
    prior.update(compound_examples.identity(occlusion.recipe(i)) for i in range(occlusion.COUNT))
    prior.update(compound_examples.identity(pair[0]) for pair in layout_transfer.panel())
    prior.update(compound_examples.identity(compound_stock.example(i)) for i in range(72))

    for source in (compound_examples, visibility, recapture):
        prior.update(
            compound_examples.identity(source.recipe(split, i))
            for split, n in source.COUNTS.items()
            for i in range(n)
        )
    programs = []
    for i in range(COUNT):
        program = compound_examples.draw(START + i, i)
        key = compound_examples.identity(program)
        if key in prior:
            raise ValueError("profile overlap")
        prior.add(key)
        programs.append(program)
    return programs


def render(tri, center, extent, seed, prefix, missing=None):
    frame = dict(center_mm=np.zeros(3), extent_mm=[extent] * 3)
    obs = dict(center_mm=center)
    for side in recapture.VIEWS:
        depth, mask, pitch = depth_views(-tri if side else tri, frame)
        if side:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        depth, mask = sensor.disturb_rays(
            depth, mask, np.random.default_rng([seed, int(bool(side))])
        )
        if side == prefix and missing is not None:
            depth[2, missing] = 0
            mask[2, missing] = False
        obs[side + "depth_mm"], obs[side + "mask"], obs["pitch_mm"] = depth, mask, np.asarray(pitch)
    return obs


def trial(program, index):
    seed = START + index
    tri = tessellate(compound_stock.build(program))
    rng = np.random.default_rng(seed)
    rotation, offset = sensor.pose(rng)
    world = tri @ rotation.T + offset
    lo, hi = world.min((0, 1)), world.max((0, 1))
    center = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((np.max(hi - lo) + 10) / 5)
    local = world - center
    action = 1 + (index // 4) % 2
    prefix = recapture.VIEWS[action - 1]
    y, x = np.indices((64, 64)) - rng.integers(26, 39, size=(2, 1, 1))
    missing = x * x + y * y < (8 + 2 * np.sin(3 * np.arctan2(y, x))) ** 2
    markers = fiducials.CORNERS * 90
    errors = rng.standard_normal((3, len(markers), 3))
    result = {}
    for arm in ARMS:

        def move(points):
            if arm in ("yaw", "common_yaw"):
                return points @ Rotation.from_euler("z", 2, degrees=True).as_matrix().T
            if arm in ("shift", "common_shift", "slip", "biased_survey", "small_shift"):
                return points + [0, 0.15 if arm == "small_shift" else 0.5, 0]
            return points

        common = arm in ("common_shift", "common_yaw", "biased_survey")
        initial = render(move(local) if common else local, center, extent, seed, prefix, missing)
        fresh = render(
            move(local),
            center,
            extent,
            seed + COUNT,
            prefix,
            missing if arm == "persistent" else None,
        )
        replacement = recapture.replace_view(
            initial, prefix, fresh[prefix + "depth_mm"][2], fresh[prefix + "mask"][2]
        )
        positions = np.stack(
            [
                move(markers) if arm == "biased_survey" else markers,
                move(markers) if common else markers,
                markers if arm == "slip" else move(markers),
            ]
        )
        observed = positions + center + errors * (0.09 if arm == "noisy_tracker" else 0.03)
        record = dict(
            schema=fiducials.SCHEMA,
            initial_sha256=opposing.camera_digest(initial),
            replacement_sha256=opposing.camera_digest(replacement),
            **dict(zip(fiducials.FIELDS, observed.tolist(), strict=True)),
        )
        check = fiducials.screen(initial, replacement, action, record)
        result[arm] = [
            check["image_decision"] == "review",
            check["fixture"]["between_captures_mm"] <= fiducials.LIMIT_MM,
            check["fixture"]["status"] == "consistent",
            check["decision"] == "review",
        ]
    return result


def run():
    programs = panel()
    if hashlib.sha256(json.dumps(programs, sort_keys=True).encode()).hexdigest() != FROZEN:
        raise ValueError("changed motion panel")
    rows = [trial(program, i) for i, program in enumerate(programs)]
    return dict(
        attempts_per_condition=len(rows),
        columns=["image", "relative_markers", "all_markers", "combined"],
        passed={arm: np.sum([row[arm] for row in rows], axis=0).tolist() for arm in ARMS},
    )


if __name__ == "__main__":
    print(json.dumps(run()))
