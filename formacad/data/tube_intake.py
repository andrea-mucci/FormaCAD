"""Generate editable curved bridges with disjoint train and test tunnel counts."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

import formacad.data.mesh_io as mesh_io_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.bridge30.v1"
LIMITS = {
    "pitch_mm": (12, 64),
    "width_ratio": (0.55, 1.5),
    "skin_ratio": (0.06, 0.29),
    "arch_ratio": (-0.55, 0.55),
    "bend_ratio": (-0.15, 0.15),
    "flare": (-0.28, 0.28),
    "twist": (-0.42, 0.42),
    "aperture": (0.43, 0.61),
    "phase": (-np.pi, np.pi),
}


def recipe(index, heldout=False):
    check(type(index) is int and index >= 0 and type(heldout) is bool, "invalid sample")
    rng = np.random.default_rng([3001, int(heldout), index])
    return dict(
        schema=SCHEMA,
        tunnels=4 + index % 2 if heldout else index % 4,
        rotation=Rotation.random(random_state=rng).as_rotvec().tolist(),
        **{name: rng.uniform(low, high) for name, (low, high) in LIMITS.items()},
    )


@lru_cache(maxsize=6)
def _grid(tunnels):
    # Each bay is an 8 by 8 patch. Remove its central 4 by 4 cells and
    # connect both skins along every exposed edge, including the apertures.
    bays = max(1, tunnels)
    xy = np.indices((8 * bays + 1, 9)).reshape(2, -1).T.astype(float)
    n = len(xy)
    faces = []
    boundary = set()
    for i in range(8 * bays):
        for j in range(8):
            if tunnels and 2 <= i % 8 < 6 and 2 <= j < 6:
                continue
            a = i * 9 + j
            b, c, d = a + 9, a + 10, a + 1
            faces.extend([(a, b, c), (a, c, d), (a + n, c + n, b + n), (a + n, d + n, c + n)])
            for edge in ((a, b), (b, c), (c, d), (d, a)):
                if edge[::-1] in boundary:
                    boundary.remove(edge[::-1])
                else:
                    boundary.add(edge)
    for a, b in sorted(boundary):
        faces.extend([(a, a + n, b + n), (a, b + n, b)])
    return xy, np.array(faces)


def mesh(r):
    check(
        r["schema"] == SCHEMA and set(r) == set(LIMITS) | {"schema", "tunnels", "rotation"},
        "unknown bridge recipe",
    )
    count = r["tunnels"]
    check(type(count) is int and 0 <= count <= 5, "invalid tunnel count")
    for name, (low, high) in LIMITS.items():
        x = r[name]
        check(type(x) in (int, float) and low <= x <= high, "invalid " + name)
    rotation = np.asarray(r["rotation"], float)
    check(
        rotation.shape == (3,) and np.isfinite(rotation).all() and np.max(abs(rotation)) <= 4,
        "invalid rotation",
    )
    grid, faces = _grid(count)
    xy = grid.copy()
    if count:
        local = np.column_stack((xy[:, 0] % 8 - 4, xy[:, 1] - 4))
        radius = abs(local).max(1)
        # Move only the two inner rings, interpolating to the fixed patch edges.
        active = (radius >= 2) & (radius < 4)
        v = local[active]
        inner = v * (4 * r["aperture"] / np.linalg.norm(v, axis=1))[:, None]
        xy[active] += (inner - 2 * v / radius[active, None]) * ((4 - radius[active, None]) / 2)
    bays = max(1, count)
    u, v = xy[:, 0] / (4 * bays) - 1, xy[:, 1] / 4 - 1
    wave = np.pi * u + r["phase"]
    x = u * bays / 2
    y = v * (1 + r["flare"] * np.sin(wave)) * r["width_ratio"] / 2 + r["bend_ratio"] * np.cos(wave)
    # Both skins use the same planar triangulation. Reject folded facets
    # before raising the skins, even if a manifold edge test would pass.
    a, b, c = np.column_stack((x, y))[faces[(faces < len(x)).all(1)]].transpose(1, 0, 2)
    d, e = b - a, c - a
    check(np.all(d[:, 0] * e[:, 1] > d[:, 1] * e[:, 0]), "folded patch")
    mid = r["arch_ratio"] * (1 - u * u) + r["twist"] * u * v
    half = 0.5 * r["skin_ratio"] * (1 + 0.22 * np.sin(wave) * v)
    vertices = np.concatenate([np.column_stack((x, y, mid + sign * half)) for sign in (1, -1)])
    return ((vertices * r["pitch_mm"]) @ Rotation.from_rotvec(rotation).as_matrix().T)[faces]


def record(index, heldout):
    r = recipe(index, heldout)
    meta = mesh_io_module.inspect(mesh(r))[0]
    check(
        meta["vertices"] - meta["faces"] // 2 == 2 - 2 * r["tunnels"],
        "unexpected Euler characteristic",
    )
    return dict(
        index=index, split="test" if heldout else "train", recipe=r, genus=r["tunnels"], mesh=meta
    )


def dataset(path, train=7680, test=512):
    check(train > 0 and test > 0, "both partitions required")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "bridges.jsonl"
        with stage.open("w") as out:
            for heldout, count in ((False, train), (True, test)):
                for i in range(count):
                    row = record(i, heldout)
                    digest = row["mesh"]["normalized_sha256"]
                    check(digest not in seen, "duplicate bridge")
                    seen.add(digest)
                    print(json.dumps(row, allow_nan=False), file=out)
        os.link(stage, path)


def export(recipe, output):
    from formacad.models.channel_field import write_stl

    tri = mesh(recipe)
    _, arrays = mesh_io_module.targets(tri)
    output.mkdir(parents=True)
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False) + "\n")
    write_stl(output / "part.stl", tri)
    np.savez_compressed(output / "observations.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("dataset")
    make.add_argument("path", type=Path)
    make.add_argument("--train", type=int, default=7680)
    make.add_argument("--test", type=int, default=512)
    show = commands.add_parser("export")
    show.add_argument("recipe", type=Path)
    show.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "dataset":
        dataset(args.path, args.train, args.test)
    else:
        row = json.loads(args.recipe.read_text())
        export(row.get("recipe", row), args.output)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"surface": "mesh_io_module"})
