"""Optional learned-field or full-mesh conversion to a reduced, editable faceted solid."""

import argparse
import copy
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer

from . import organic37_reduce, organic16, repair29, sections23
from .generate28 import read
from .organic16_mesh import BINARY_LIMIT, check, inspect, read_mesh

SCHEMA = "formacad.cage37.v1"
LIMIT = 1024
DEFAULT = dict(height=1.0, waist=1.0, taper=1.0, twist_deg=0.0)


def genus(meta):
    return 1 - (meta["vertices"] - meta["faces"] // 2) // 2


def infer(tri, budget=768):
    """Require actual simplification and preserve the measured shell genus."""
    check(type(budget) is int and 8 <= budget <= LIMIT, "invalid budget")
    tri = np.asarray(tri, float)
    source = inspect(tri, limit=BINARY_LIMIT)[0]
    reduced = organic37_reduce.contract(tri, min(budget, len(tri) // 2))
    meta = inspect(reduced)[0]
    check(genus(meta) == genus(source), "changed tunnel count")
    check(abs(meta["volume_mm3"] / source["volume_mm3"] - 1) <= 0.05, "excessive volume drift")
    xyz, ids = np.unique(reduced.reshape(-1, 3), axis=0, return_inverse=True)
    return dict(
        schema=SCHEMA,
        vertices_mm=xyz.tolist(),
        faces=ids.reshape(-1, 3).tolist(),
        tunnels=genus(source),
        controls=DEFAULT.copy(),
    )


def geometry(recipe):
    check(type(recipe) is dict and recipe.get("schema") == SCHEMA, "invalid cage")
    v, f = recipe.get("vertices_mm"), recipe.get("faces")
    check(
        type(v) is list and 4 <= len(v) <= LIMIT and type(f) is list and 4 <= len(f) <= LIMIT,
        "invalid cage size",
    )
    check(
        all(
            type(p) is list
            and len(p) == 3
            and all(type(x) in (int, float) and abs(x) <= 1e6 for x in p)
            for p in v
        ),
        "invalid vertex",
    )
    check(
        all(
            type(p) is list and len(p) == 3 and all(type(i) is int and 0 <= i < len(v) for i in p)
            for p in f
        ),
        "invalid index",
    )
    xyz, faces = np.asarray(v, float), np.asarray(f)
    meta = inspect(xyz[faces])[0]
    check(
        meta["vertices"] == len(v)
        and type(recipe.get("tunnels")) is int
        and genus(meta) == recipe["tunnels"],
        "inconsistent cage",
    )
    c = recipe.get("controls")
    check(
        type(c) is dict
        and c.keys() == DEFAULT.keys()
        and all(
            type(x) in (int, float) and (-90 <= x <= 90 if k == "twist_deg" else 0.5 <= x <= 2)
            for k, x in c.items()
        ),
        "invalid controls",
    )
    center = np.array(meta["center_mm"])
    t = (xyz[:, 2] - xyz[:, 2].min()) / meta["extent_mm"][2]
    # Blend waist and top scales in log space so the scale stays positive.
    scale = c["waist"] ** (4 * t * (1 - t)) * c["taper"] ** t
    angle = np.deg2rad(c["twist_deg"]) * t
    x, y = (xyz[:, :2] - center[:2]).T
    xyz[:, 0] = center[0] + scale * (x * np.cos(angle) - y * np.sin(angle))
    xyz[:, 1] = center[1] + scale * (x * np.sin(angle) + y * np.cos(angle))
    xyz[:, 2] = xyz[:, 2].min() + t * meta["extent_mm"][2] * c["height"]
    tri = xyz[faces]
    actual = inspect(tri)[0]
    check(genus(actual) == genus(meta), "edit changed topology")
    return tri, actual


def edit(recipe, **controls):
    result = copy.deepcopy(recipe)
    geometry(result)
    result["controls"].update(controls)
    geometry(result)
    return result


def verify(shape, meta):
    check(sections23.checked(shape, meta["volume_mm3"]) == genus(meta), "changed solid topology")
    tester = BOPAlgo_ArgumentAnalyzer()
    tester.SetShape1(shape.wrapped)
    tester.SelfInterMode = True
    tester.StopOnFirstFaulty = True
    tester.Perform()
    check(
        not (tester.HasErrors() or tester.HasWarnings() or tester.HasFaulty()),
        "unsafe or intersecting solid",
    )


def export(recipe, path):
    tri, meta = geometry(recipe)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "part.step"
        try:
            faces = [
                cq.Face.makeFromWires(cq.Wire.makePolygon(p.tolist(), close=True)) for p in tri
            ]
            shape = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
            verify(shape, meta)
            check(shape.exportStep(str(file)) is not None, "STEP export failed")
            restored = repair29.reopen(file)
            verify(restored, meta)
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"cage export failed: {exc}") from exc
        file.chmod(0o600)
        os.link(file, path)
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=768)
    parser.add_argument("--field", type=Path, help="Gen-28 weights for registered NPZ input")
    for k in DEFAULT:
        parser.add_argument("--" + k.replace("_", "-"), type=float)
    args = parser.parse_args()
    os.umask(0o077)
    path = args.source
    if args.field:
        from . import field28, generate30, organic37_field

        check(path.suffix.lower() == ".npz", "expected registered NPZ")
        recipe = organic37_field.predict(
            field28.load(args.field), generate30.observations(path), args.budget
        )
    elif path.suffix.lower() == ".json":
        recipe = read(path)
    else:
        check(path.stat().st_size <= 32 * 1024**2, "excessive mesh")
        recipe = infer(read_mesh(path.read_bytes(), path.suffix.lower()), args.budget)
    recipe = edit(recipe, **{k: vars(args)[k] for k in DEFAULT if vars(args)[k] is not None})
    args.output.mkdir(parents=True)
    shape = export(recipe, args.output / "part.step")
    organic16.write(args.output / "recipe.json", recipe)
    print(dict(review_required=True, faces=len(shape.Faces()), tunnels=recipe["tunnels"]))


if __name__ == "__main__":
    main()
