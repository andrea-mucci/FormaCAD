"""Build an offline viewer from two verified FreeCAD STEP exports per reference."""

import argparse
import base64
from hashlib import sha256
import json
import math
from pathlib import Path

import cadquery as cq

PARTS = {
    "p00226": (
        "Square window",
        "Six holes flank a square opening. The edit widens only the square.",
    ),
    "p00000": (
        "Linked diameters",
        "One dimension drives the central boss, two posts and four holes. A single edit changes all seven features.",
    ),
    "p00323": (
        "Raised hub",
        "The central boss widens while the four smaller posts retain their original diameter.",
    ),
    "p00130": (
        "Equal volume",
        "The enlarged bore removes exactly as much material as the four wider posts add. The volume stays constant even though the shape changes.",
    ),
    "p00200": (
        "Blind pocket",
        "The central recess has a floor. Its diameter changes independently of the surrounding posts.",
    ),
    "p00052": (
        "Six posts",
        "The square opening passes through the disk. Rotate the disk to see where the cut exits.",
    ),
    "p00254": (
        "Bored plate",
        "The center bore widens independently of two holes along X and the four outer holes.",
    ),
    "p00093": (
        "Recessed disk",
        "The center pocket stops inside the disk. The two smaller holes pass all the way through.",
    ),
}
LABELS = {
    "plate": ("Stock width", "Stock depth", "Stock thickness"),
    "disk": ("Disk diameter", "Stock thickness"),
    "bore": ("Center bore diameter",),
    "square": ("Square side",),
    "boss": ("Boss diameter", "Boss height"),
    "pocket": ("Pocket diameter", "Pocket depth"),
    "xholes": ("X hole diameter",),
    "yholes": ("Y hole diameter",),
    "xposts": ("X post diameter", "X post height"),
    "yposts": ("Y post diameter", "Y post height"),
    "corners": ("Outer hole diameter",),
    "studs": ("Outer post diameter", "Outer post height"),
}


def labels(row):
    names = [[] for _ in row["values"]]
    tokens = iter(row["tokens"])
    for op in tokens:
        for name in LABELS[op]:
            names[int(next(tokens)[1:])].append(name)
    return [" / ".join(group) for group in names]


def signature(f):
    return tuple(round(x, 6) for x in (*f.Center().toTuple(), f.Area()))


def mesh(s, other):
    # Keep exact sharp boundaries between distinct STEP faces. Interpolate
    # analytic normals inside each face instead of shading flat facets.
    unchanged = {signature(f) for f in other.Faces()}
    vertices = []
    triangles = []
    for f in s.Faces():
        pts, faces = f.tessellate(0.04, 0.13)
        if not faces:
            raise ValueError("empty face")
        offset = len(vertices)
        changed = int(signature(f) not in unchanged and f.BoundingBox().zlen > 0.001)
        for point in pts:
            normal = f.normalAt(point)
            vertices.append([round(x, 6) for x in (*point.toTuple(), *normal.toTuple())])
        triangles.extend([a + offset, b + offset, c + offset, changed] for a, b, c in faces)
    if not any(t[-1] for t in triangles):
        raise ValueError("no moving walls")
    return dict(v=vertices, t=triangles)


def encoded(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"file changed: {path}")
    return base64.b64encode(data).decode("ascii")


def example(root, row):
    key = row["id"]
    folder = root / key
    result = json.loads((folder / "result.json").read_text())
    if (
        result["id"] != key
        or not result["ok"]
        or [p["edit"] for p in result["checks"]] != [{}, *row["edits"]]
    ):
        raise ValueError("missing verified states")
    native = encoded(folder / "part.FCStd", result["native_sha256"])
    checks = result["checks"]
    downloads = [encoded(folder / c["step"], c["sha256"]) for c in checks]
    shapes = [cq.importers.importStep(str(folder / c["step"])).val() for c in checks]
    volumes = [s.Volume() for s in shapes]
    if not all(
        math.isclose(v, c["volume_mm3"], rel_tol=1e-6) for v, c in zip(volumes, checks, strict=True)
    ):
        raise ValueError("volume changed")
    ((field, value),) = row["edits"][0].items()
    title, note = PARTS[key]
    return dict(
        id=key,
        title=title,
        note=note,
        prompt=row["prompt"],
        names=labels(row),
        dims=row["values"],
        slot=int(field[1:]),
        value=value,
        volumes=volumes,
        meshes=[mesh(shapes[i], shapes[1 - i]) for i in range(2)],
        native=native,
        steps=downloads,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=Path, default=Path("runs/hybrid-data/requests.jsonl"))
    p.add_argument("--native", type=Path, default=Path("runs/hybrid-native"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = {r["id"]: r for r in map(json.loads, a.requests.read_text().splitlines())}
    data = [example(a.native, rows[key]) for key in PARTS]
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("hybrid-gallery.html").read_text()
    if template.count("/*MODELS*/") != 1:
        raise ValueError("missing data location")
    a.output.write_text(template.replace("/*MODELS*/", payload))
    print(f"{len(data)} reference designs, {a.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
