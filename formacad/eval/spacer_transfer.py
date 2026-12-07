"""Fixed-frame independent OCCT height transfer. See TRANSFER54.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import camera, private_io, sensor
from formacad.data.mesh_io import depth_views
from formacad.eval import specimen_study as study


def spacer(seed):
    import cadquery as cq

    rng = np.random.default_rng(seed)
    radius, height = rng.uniform([22, 18], [32, 42])
    wall = rng.uniform(6, 10)
    plane = cq.Workplane("XY")
    if seed % 2:
        part = (
            plane.circle(radius)
            .circle(radius - wall)
            .extrude(height)
            .cut(
                plane.transformed(offset=(radius / 2, 0, height / 2)).box(
                    radius + 2, wall * 1.5, height + 2
                )
            )
        )
    else:
        part = (
            plane.polygon(6, 2 * radius)
            .extrude(height)
            .cut(plane.circle(radius - wall).extrude(height))
        )
    solid = part.val()
    if not solid.isValid() or len(solid.Solids()) != 1:
        raise ValueError("invalid spacer")
    vertices, faces = solid.tessellate(0.025, 0.18)
    tri = np.array([v.toTuple() for v in vertices])[np.asarray(faces)] - [0, 0, height / 2]
    yaw = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True).as_matrix()
    return tri @ yaw.T + rng.uniform(-5, 5, 3), float(height)


def capture(tri, seed, condition):
    rng = np.random.default_rng([seed, int(condition == "repeat")])
    rotation, shift = sensor.pose(rng)
    if condition == "pose":
        rotation = Rotation.from_euler("x", 6, degrees=True).as_matrix() @ rotation
    world = tri @ rotation.T + shift
    obs = dict(center_mm=np.zeros(3))
    scale = 1.04 if condition == "bias" else 1.0
    for prefix in camera.VIEWS:
        moved = world + [0, 0, 0.9] if prefix and condition == "motion" else world
        depth, mask, pitch = depth_views(
            -moved if prefix else moved, dict(center_mm=np.zeros(3), extent_mm=[96] * 3)
        )
        if prefix:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        depth, mask = sensor.disturb_rays(depth, mask, rng)
        if not prefix and condition == "partial":
            mask[2, :, 14:50] = False
            depth[~mask] = 0
        obs.update(
            {
                prefix + "mask": mask,
                prefix + "depth_mm": depth * scale,
                "pitch_mm": np.asarray(pitch * scale),
            }
        )
    return obs


def example(seed, *, pilot):
    tri, height = spacer(seed)
    captures = {c: capture(tri, seed, c) for c in study.CONDITIONS}
    binding = hashlib.sha256(tri.tobytes())
    for condition, obs in captures.items():
        if not obs["mask"][2].any():
            binding.update(b"missing upper view")
            captures[condition] = None
        else:
            binding.update(camera.camera_digest(obs).encode())
    return dict(
        creator=seed,
        family=seed % 2,
        split="pilot" if pilot else "confirmation",
        evidence_sha256=binding.hexdigest(),
        height_mm=height,
        uncertainty_mm=0.0,
        captures=captures,
    )


def panel(pilot, n):
    start = 54031000 if pilot else 54041000
    with ProcessPoolExecutor(max_workers=3) as pool:
        for offset in range(0, n, 24):
            yield from pool.map(
                partial(example, pilot=pilot), range(start + offset, start + min(n, offset + 24))
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    pilot = study.evaluate(panel(True, 32), pilot=True)
    path = args.output / "pilot"
    if not args.confirm and not args.verify:
        private_io.private_output(path)
    private_io.study_results(path, *pilot, verify=args.verify or args.confirm)
    result = pilot[1]
    if args.confirm:
        n = result["required"]
        evidence, result = study.evaluate(panel(False, n), pilot=False, required=n)
        for i, key in enumerate(("hex", "open_ring")):
            result[key] = study.summary(evidence["rows"][i::2])
        path = args.output / "confirmation"
        if not args.verify:
            private_io.private_output(path)
        private_io.study_results(path, evidence, result, verify=args.verify)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
