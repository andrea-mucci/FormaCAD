"""Editable, tilted organic arcs and loops with known tunnel counts."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

import formacad.models.channel_field as channel_field_module
from formacad.data.mesh_io import check, inspect, targets


def recipe(index, heldout=False):
    rng = np.random.default_rng([2907, int(heldout), index])
    closed = index % 2 == 0
    return dict(
        schema="formacad.sweep29.v1",
        radius_mm=rng.uniform(18, 55),
        thickness_ratio=rng.uniform(0.035, 0.19),
        aspect=rng.uniform(0.6, 1.5),
        angle_deg=360.0 if closed else rng.uniform(90, 321),
        waves=int(rng.integers(4, 6) if heldout else rng.integers(1, 4)),
        bend=rng.uniform(0.02, 0.20),
        taper=rng.uniform(0.02, 0.32),
        phase=rng.uniform(-np.pi, np.pi),
        rotation=Rotation.random(random_state=rng).as_rotvec().tolist(),
    )


def mesh(r):
    check(r["schema"] == "formacad.sweep29.v1", "unknown recipe")
    radius, ratio, aspect, angle, w, bend, taper, phase = [
        r[k]
        for k in (
            "radius_mm",
            "thickness_ratio",
            "aspect",
            "angle_deg",
            "waves",
            "bend",
            "taper",
            "phase",
        )
    ]
    check(
        1 <= radius <= 1000
        and 0.01 <= ratio <= 0.25
        and 0.4 <= aspect <= 2
        and 30 <= angle <= 360
        and type(w) is int
        and 1 <= w <= 6
        and 0 <= bend <= 0.3
        and 0 <= taper <= 0.4
        and np.isfinite(phase),
        "invalid sweep",
    )
    rotation = np.asarray(r["rotation"], float)
    check(rotation.shape == (3,) and np.isfinite(rotation).all(), "invalid rotation")
    loop = angle == 360
    a = np.linspace(0, np.deg2rad(angle), 48, endpoint=not loop)[:, None]
    b = np.arange(16)[None, :] * np.pi / 8
    wave = w * a + phase
    width = ratio * (1 + taper * np.sin(wave))
    rho = 1 + 0.4 * bend * np.sin(wave) + width * np.cos(b)
    z = bend * np.cos(wave) + aspect * width * np.sin(b)
    points = radius * np.stack((rho * np.cos(a), rho * np.sin(a), z), axis=-1)
    p = points if loop else points[:-1]
    u = np.roll(points, -1, 0)[: len(p)]
    v, uv = np.roll(p, -1, 1), np.roll(u, -1, 1)
    tri = np.stack((p, u, uv, p, uv, v), axis=2).reshape(-1, 3, 3)
    if not loop:
        for ring in (points[0], points[-1, ::-1]):
            cap = np.stack(
                (ring, np.roll(ring, -1, 0), np.broadcast_to(ring.mean(0), ring.shape)), axis=1
            )
            tri = np.concatenate((tri, cap))
    return tri @ Rotation.from_rotvec(rotation).as_matrix().T


def record(i, heldout):
    r = recipe(i, heldout)
    meta = inspect(mesh(r))[0]
    genus = int(r["angle_deg"] == 360)
    # inspect verifies a single connected oriented closed triangulation.
    check(meta["vertices"] - meta["faces"] // 2 == 2 - 2 * genus, "unexpected Euler characteristic")
    return dict(split="test" if heldout else "train", index=i, recipe=r, genus=genus, mesh=meta)


def dataset(path, train, test):
    check(train > 0 and test > 0, "both partitions required")
    seen = set()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "index.jsonl"
        with stage.open("w") as f:
            for heldout, count in [(False, train), (True, test)]:
                for i in range(count):
                    row = record(i, heldout)
                    fp = row["mesh"]["normalized_sha256"]
                    check(fp not in seen, "repeated geometry")
                    seen.add(fp)
                    f.write(json.dumps(row, allow_nan=False) + "\n")
        os.link(stage, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("dataset")
    make.add_argument("path", type=Path)
    make.add_argument("--train", type=int, default=3840)
    make.add_argument("--test", type=int, default=256)
    export = sub.add_parser("export")
    export.add_argument("recipe", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "dataset":
        dataset(args.path, args.train, args.test)
    else:
        r = json.loads(args.recipe.read_text())
        tri = mesh(r.get("recipe", r))
        _, arrays = targets(tri)
        args.output.mkdir(parents=True)
        channel_field_module.write_stl(args.output / "part.stl", tri)
        np.savez_compressed(args.output / "observations.npz", **arrays)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"field29": "channel_field_module"})
