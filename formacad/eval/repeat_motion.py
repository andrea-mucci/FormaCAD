"""Fresh paired camera screen check. Force one retake per design without a learned selector."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import compound_examples, opposing, recapture, visibility
from formacad.data.mesh_io import depth_views
from formacad.eval.bench_v1 import sensor
from formacad.inspect import alignment
from formacad.kernel import compound_stock
from formacad.kernel.section_loft import tessellate

COUNT = 96
START = 4890000
FROZEN = "45d594538660273265fe410b3955a3fa690800c97f6e61691bc60af053f2e7c4"


def panel():
    prior = {
        compound_examples.identity(source.recipe(split, i))
        for source in (compound_examples, visibility, recapture)
        for split, count in source.COUNTS.items()
        for i in range(count)
    }
    programs = []
    for i in range(COUNT):
        program = compound_examples.draw(START + i, i)
        identity = compound_examples.identity(program)
        if identity in prior:
            raise ValueError("overlapping profile")
        prior.add(identity)
        programs.append(program)
    return programs


def screen(program, index):
    seed = START + index
    tri = tessellate(compound_stock.build(program))
    _, initial = opposing.capture_triangles(tri, seed)
    rotation, offset = sensor.pose(np.random.default_rng([450, seed]))
    local = tri @ rotation.T + offset - initial["center_mm"]
    camera = dict(center_mm=np.zeros(3), extent_mm=[62 * float(initial["pitch_mm"])] * 3)
    action = 1 + (index // 4) % 2
    prefix = recapture.VIEWS[action - 1]
    # A circular outage replaces the training strip. Location is independent of labels.
    y, x = np.indices((64, 64))
    missing = (x - 30) ** 2 + (y - 34) ** 2 <= 9**2
    for field in ("mask", "depth_mm"):
        initial[prefix + field][2, missing] = 0
    moved = dict(
        aligned=local,
        persistent=local,
        side_half=local + [0, 0.5, 0],
        side_two=local + [0, 2, 0],
        depth_one=local + [0, 0, 1],
        yaw_two=local @ Rotation.from_euler("z", 2, degrees=True).as_matrix().T,
    )
    result = {}
    for arm, points in moved.items():
        depth, mask, _ = depth_views(-points if prefix else points, camera)
        if prefix:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        depth, mask = sensor.disturb_rays(depth[2:], mask[2:], np.random.default_rng([4819, seed]))
        if arm == "persistent":
            depth[0, missing] = 0
            mask[0, missing] = False
        repeat = recapture.replace_view(initial, prefix, depth[0], mask[0])
        check = alignment.repeat_screen(initial, repeat, action)
        result[arm] = (
            check["patch_pixels"] <= check["limit_pixels"],
            check["decision"] == "review",
        )
    return result


def run():
    programs = panel()
    if hashlib.sha256(json.dumps(programs, sort_keys=True).encode()).hexdigest() != FROZEN:
        raise ValueError("changed panel")
    rows = [screen(program, index) for index, program in enumerate(programs)]
    return dict(
        attempts_per_condition=len(rows),
        passed_patch_then_combined={
            arm: np.sum([row[arm] for row in rows], axis=0).tolist() for arm in rows[0]
        },
    )


if __name__ == "__main__":
    print(json.dumps(run()))
