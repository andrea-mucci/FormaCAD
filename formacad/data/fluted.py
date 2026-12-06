"""Generate reproducible, editable fluted shapes with blind wells and through channels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial import Delaunay

from formacad.data.mesh_io import check, targets

SCHEMA = "formacad.fluted28.v1"


def design(index):
    check(type(index) is int and index >= 0, "invalid design number")
    rng = np.random.default_rng([28, index])
    count = 1 + index % 3
    return dict(
        schema=SCHEMA,
        channels=count,
        through=(index // 3) % (count + 1),
        radius_mm=rng.uniform(18, 49),
        height_mm=rng.uniform(24, 110),
        bore_fraction=rng.uniform(0.09, 0.25 if count > 1 else 0.59),
        floor_fraction=rng.uniform(0.08, 0.36),
        lobes=int(rng.integers(3, 9)),
        flute=rng.uniform(0.025, 0.14),
        twist=rng.uniform(-1.1, 1.1),
        waist=rng.uniform(-0.19, 0.19),
        bend=rng.uniform(-0.38, 0.38),
        aspect=rng.uniform(0.68, 1.24),
    )


def strip(a, b):
    c, d = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    return np.concatenate((np.stack((a, c, b), 1), np.stack((c, d, b), 1)))


def mesh(r):
    """Triangulate ordered horizontal sections. The floor is an explicit level."""
    n, g = r["channels"], r["through"]
    check(
        r["schema"] == SCHEMA and type(n) is type(g) is int and 0 <= g <= n and 1 <= n <= 3,
        "invalid channels",
    )
    check(type(r["lobes"]) is int and 3 <= r["lobes"] <= 10, "invalid lobes")
    for key, lo, hi in [
        ("radius_mm", 1, 500),
        ("height_mm", 1, 500),
        ("floor_fraction", 0.05, 0.4),
        ("bore_fraction", 0.05, 0.60 if n == 1 else 0.25),
        ("flute", 0, 0.15),
        ("twist", -1.2, 1.2),
        ("waist", -0.2, 0.2),
        ("bend", -0.4, 0.4),
        ("aspect", 0.6, 1.3),
    ]:
        check(type(r[key]) in (int, float) and lo <= r[key] <= hi, "invalid " + key)

    def circle(k):
        t = np.arange(k) * 2 * np.pi / k
        return t, np.column_stack((np.cos(t), np.sin(t)))

    t, unit = circle(48)
    outer = unit * (1 + r["flute"] * np.cos(r["lobes"] * t))[:, None]
    rim = 0.76 * unit
    holes = [
        center + r["bore_fraction"] * circle(20)[1]
        for center in circle(n)[1] * (0.4 if n > 1 else 0)
    ]

    def lift(x, h):
        angle = h * r["twist"]
        c, s = np.cos(angle), np.sin(angle)
        xy = x @ np.array([[c, s], [-s, c]])
        xy *= 1 + r["waist"] * np.sin(np.pi * h)
        xy[:, 0] += r["bend"] * np.sin(np.pi * h)
        xy *= r["radius_mm"] * np.array([1, r["aspect"]])
        return np.column_stack((xy, np.full(len(x), h * r["height_mm"])))

    def cap(h, count):
        # Empty circumcircles triangulate each circular opening independently.
        xy = np.vstack([rim, *holes[:count]])
        rings = np.repeat(np.arange(count + 1), [len(rim)] + [20] * count)
        faces = Delaunay(xy).simplices
        labels = rings[faces]
        keep = ~((labels[:, 0] > 0) & (labels == labels[:, :1]).all(1))
        return np.concatenate((lift(xy, h)[faces[keep]], strip(lift(outer, h), lift(rim, h))))

    pieces = [cap(0, g)[:, ::-1], cap(1, n)]
    floor = r["floor_fraction"]
    levels = np.r_[np.linspace(0, floor, 4), np.linspace(floor, 1, 10)[1:]]
    for i, ring in enumerate([outer, *holes]):
        start = 0 if i <= g else 3
        layers = [lift(ring, h) for h in levels[start:]]
        if start:
            top = layers[0]
            pieces.append(
                np.stack(
                    (top, np.roll(top, -1, axis=0), np.broadcast_to(top.mean(0), top.shape)), 1
                )
            )
        for a, b in zip(layers, layers[1:]):
            pieces.append(strip(b, a) if i else strip(a, b))
    return np.concatenate(pieces).astype("<f4").astype(float)


def sample(recipe):
    tri = mesh(recipe)
    meta, arrays = targets(tri)
    # For a closed orientable triangular surface E = 3F/2.
    check(2 * meta["vertices"] - meta["faces"] == 4 - 4 * recipe["through"], "unexpected topology")
    return meta, dict(triangles_mm=tri, **arrays)


def build(output, count):
    """Resume deterministic training-only generation and verify existing payloads."""

    check(count > 0, "empty corpus")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for i in range(count):
        recipe = design(i)
        folder = output / f"shape-{i:06}"
        if not folder.exists():
            meta, arrays = sample(recipe)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp) / "shape"
                stage.mkdir()
                np.savez_compressed(stage / "observations.npz", **arrays)
                digest = hashlib.sha256((stage / "observations.npz").read_bytes()).hexdigest()
                record = dict(
                    split="train", origin="synthetic", recipe=recipe, mesh=meta, sha256=digest
                )
                (stage / "record.json").write_text(json.dumps(record, sort_keys=True) + "\n")
                stage.rename(folder)
        row = json.loads((folder / "record.json").read_text())
        check(
            row["recipe"] == recipe and row["split"] == "train" and row["origin"] == "synthetic",
            "changed recipe",
        )
        check(
            hashlib.sha256((folder / "observations.npz").read_bytes()).hexdigest() == row["sha256"],
            "changed payload",
        )
        key = row["mesh"]["normalized_sha256"]
        check(key not in seen, "duplicate shape")
        seen.add(key)
        rows.append(json.dumps(dict(folder=folder.name, **row), sort_keys=True))
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    index = output / "index.jsonl"
    if index.exists():
        check(
            rows[: len(index.read_text().splitlines())] == index.read_text().splitlines(),
            "would replace published records",
        )
    pending = output / "index.tmp"
    pending.write_text("\n".join(rows) + "\n")
    pending.replace(index)


def export(recipe, output):
    """Rebuild an edited recipe in millimetres without overwriting another part."""
    _, arrays = sample(recipe)
    tri = arrays["triangles_mm"]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    facets = np.zeros(
        len(tri), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
    )
    facets["normal"] = normal
    facets["vertices"] = tri
    with output.open("xb") as stream:
        stream.write(b"FormaCAD fluted mesh (mm)".ljust(80, b" "))
        stream.write(len(tri).to_bytes(4, "little"))
        stream.write(facets.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--count", type=int, default=2048)
    mode.add_argument("--rebuild", type=Path, help="Edited record JSON to export as binary STL")
    args = parser.parse_args()
    os.umask(0o077)
    if args.rebuild:
        export(json.loads(args.rebuild.read_text())["recipe"], args.output)
    else:
        build(args.output, args.count)
