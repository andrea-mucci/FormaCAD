"""Original, procedurally lobed forms and deliberately invalid intake controls."""

from copy import deepcopy
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from formacad.data.sources import SCHEMA, build, check, digest


def pod(lobes, rings=10, sides=24):
    vertices = [[0, 0, 24]]
    faces = []
    for j in range(1, rings):
        t = np.pi * j / rings
        for i in range(sides):
            a = 2 * np.pi * i / sides
            r = 14 * np.sin(t) * (1 + 0.16 * np.cos(lobes * a + t) * np.sin(t))
            vertices.append([r * np.cos(a), r * np.sin(a), 24 * np.cos(t)])
    vertices.append([0, 0, -24])
    for i in range(sides):
        a, b = 1 + i, 1 + (i + 1) % sides
        faces.append([0, a, b])
        for _ in range(rings - 2):
            faces.extend([[a, a + sides, b], [b, a + sides, b + sides]])
            a += sides
            b += sides
        faces.append([a, len(vertices) - 1, b])
    return np.array(vertices)[np.array(faces)]


def encode(tri, fmt):
    def xyz(v):
        return " ".join(map(str, v))

    if fmt == "obj":
        lines = []
        for i, t in enumerate(tri):
            lines.extend("v " + xyz(v) for v in t)
            lines.append(f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}")
        return ("\n".join(lines) + "\n").encode()
    if fmt == "binary":
        return (
            b"synthetic".ljust(80, b" ")
            + struct.pack("<I", len(tri))
            + b"".join(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0) for t in tri)
        )
    lines = ["solid pod"]
    for t in tri:
        lines.extend(["facet normal 0 0 0", "outer loop"])
        lines.extend("vertex " + xyz(v) for v in t)
        lines.extend(["endloop", "endfacet"])
    return ("\n".join(lines) + "\nendsolid pod\n").encode()


def fixture(root, key, tri, split="train", fmt="obj"):
    data = encode(tri, fmt)
    file = key + (".obj" if fmt == "obj" else ".stl")
    (root / file).write_bytes(data)
    return dict(
        schema=SCHEMA,
        asset_id=key,
        project_id=key,
        component_id="body",
        family_id=key,
        parent_asset_ids=[],
        creator_id="generator",
        creator_credit="FormaCAD procedural fixture",
        source="cadbench.organic16_demo.pod",
        revision="1",
        retrieved_utc="2000-01-01T00:00:00Z",
        units="mm",
        unit_evidence="Generator uses millimetres",
        path=file,
        sha256=digest(data),
        status="reviewed",
        split=split,
        rights=dict(
            license="Synthetic test fixture",
            evidence_id="generator",
            acquisition="allow",
            local_training="allow",
            commercial_use="unknown",
            redistribution="unknown",
            weight_release="unknown",
        ),
    )


def manifest(root, rows):
    path = root / "inventory.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def demo(root):
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for n, (split, fmt) in enumerate(
        zip(("train", "validation", "test"), ("obj", "binary", "ascii"), strict=True), 3
    ):
        r = fixture(root, f"pod{n}", pod(n), split, fmt)
        description = f"A tapered seed form with {n} twisting lobes."
        file = f"caption{n}.txt"
        (root / file).write_bytes(description.encode())
        r["caption"] = dict(
            status="reviewed",
            source="synthetic template",
            origin="synthetic",
            creator_credit=r["creator_credit"],
            creator_id=r["creator_id"],
            rights=deepcopy(r["rights"]),
            path=file,
            sha256=digest(description.encode()),
        )
        rows.append(r)
    denied = fixture(root, "unreviewed", pod(6))
    denied["rights"]["local_training"] = "unknown"
    rows.extend(
        [
            denied,
            fixture(root, "open", pod(7)[:-1]),
            fixture(root, "duplicateA", pod(8)),
            fixture(root, "duplicateB", pod(8)[::-1] * 2 + 8, "test"),
        ]
    )
    return build(manifest(root, rows), root / "dataset")


def benchmark():
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo"
        report = demo(root)
        data = root / "dataset"
        errors = json.loads((data / "quarantine.json").read_text())
        check(
            errors
            == {
                "unreviewed": "permission withheld or unknown",
                "open": "open mesh",
                "duplicateA": "connected assets cross splits",
                "duplicateB": "connected assets cross splits",
            },
            "unexpected quarantine decisions",
        )
        check(
            report["accepted"] == 3 and all(n == 1 for n in report["splits"].values()),
            "unexpected accepted set",
        )
        repeat = root / "repeat"
        build(root / "inventory.jsonl", repeat)
        check(
            (data / "index.jsonl").read_bytes() == (repeat / "index.jsonl").read_bytes(),
            "nonreproducible index",
        )
        for line in (data / "index.jsonl").read_text().splitlines():
            row = json.loads(line)
            check(
                digest((repeat / row["file"]).read_bytes()) == row["sha256"],
                "array digest mismatch",
            )
            with np.load(data / row["file"], allow_pickle=False) as a:
                check(
                    a["points_mm"].shape == (2048, 3) and np.isfinite(a["points_mm"]).all(),
                    "bad points",
                )
                check(np.allclose(np.linalg.norm(a["normals"], axis=1), 1), "bad normals")
                check(
                    a["depth_mm"].shape == (3, 64, 64) and a["mask"].any(axis=(1, 2)).all(),
                    "bad views",
                )
        return dict(
            scope="Procedural closed lobed surfaces and negative controls. One synthetic creator. No remote assets.",
            accepted=3,
            formats=["triangular OBJ", "binary STL", "ASCII STL"],
            quarantine=errors,
            reproducible_files=3,
            points_per_asset=2048,
            orthographic_views_per_asset=3,
            depth_resolution=[64, 64],
            paired_synthetic_captions=3,
        )
