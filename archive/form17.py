"""Review a neural match, then build or edit a bounded radial solid in millimetres."""

import argparse
import json
import math
from pathlib import Path
import re
import tempfile

import cadquery as cq
import numpy as np
import torch

from . import multi17, multi17_shapes as shapes, organic16_mesh as surface


@torch.inference_mode()
def rank(*, text=None, sample=None, count=5, weights=None):
    """Match text against generated geometry, or a trusted local sample against labels."""
    if (text is None) == (sample is None) or not 1 <= count <= len(shapes.CLASSES):
        raise ValueError("Choose one query and a valid result count")
    model = multi17.load(weights)
    if sample is not None:
        query = model.encode_geometry([sample])
        candidates = model.encode_text([" ".join(k) for k in shapes.CLASSES])
    else:
        query = model.encode_text([text])
        # Build the gallery from surfaces, without using labels in the comparison.
        rows = []
        for key in shapes.CLASSES:
            _, arrays = surface.targets(shapes.mesh(*key, 3), n=512)
            cloud, views = multi17.features(arrays)
            rows.append(model.geometry(cloud[None], views[None])["fused"][0])
        candidates = torch.stack(rows)
    scores = (query @ candidates.T)[0]
    matches = []
    for i in scores.argsort(descending=True)[:count].tolist():
        profile, proportion, texture = shapes.CLASSES[i]
        matches.append(
            dict(
                profile=profile,
                proportion_hint=proportion,
                texture=texture,
                similarity=float(scores[i]),
            )
        )
    return dict(
        review_required=True,
        matches=matches,
        recognized_terms=sorted(set(re.findall("[a-z]+", text.lower())) & model.vocab.keys())
        if text
        else [],
        warning="Nearest radial examples only. Check orientation, shape and dimensions manually. Scores are not probabilities.",
    )


def triangles(recipe):
    keys = {"profile", "texture", "width_mm", "height_mm", "relief", "phase", "sectors"}
    if (
        set(recipe) != keys
        or recipe["profile"] not in shapes.PROFILES
        or recipe["texture"] not in shapes.TWIST
    ):
        raise ValueError("Unknown recipe field, profile or texture")
    for key in ("width_mm", "height_mm", "relief", "phase"):
        if type(recipe[key]) not in (int, float) or not math.isfinite(recipe[key]):
            raise ValueError("Expected finite numeric dimensions and controls")
    if type(recipe["sectors"]) is not int or not 16 <= recipe["sectors"] <= 96:
        raise ValueError("Choose 16 to 96 radial sectors")
    return shapes.radial(**recipe)


def solid(tri):
    faces = []
    for t in tri:
        wire = cq.Wire.makePolygon([cq.Vector(*p) for p in t], close=True)
        faces.append(cq.Face.makeFromWires(wire))
    return cq.Solid.makeSolid(cq.Shell.makeShell(faces))


def check(part, meta):
    if len(part.Solids()) != 1 or not part.isValid():
        raise ValueError("Expected one valid solid")
    box = part.BoundingBox()
    if not np.allclose(
        [box.xlen, box.ylen, box.zlen], meta["extent_mm"], rtol=1e-7, atol=1e-6
    ) or not math.isclose(part.Volume(), meta["volume_mm3"], rel_tol=1e-7):
        raise ValueError("Solid dimensions or volume changed")


def build(recipe, out):
    tri = triangles(recipe)
    meta, arrays = surface.targets(tri)
    body = solid(tri)
    check(body, meta)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        step = root / "part.step"
        body.exportStep(str(step))
        check(cq.importers.importStep(str(step)).val(), meta)
        stl = root / "part.stl"
        body.exportStl(str(stl))
        exported = surface.read_mesh(stl.read_bytes(), ".stl")
        measured = surface.inspect(exported)[0]
        if not np.allclose(measured["extent_mm"], meta["extent_mm"], rtol=1e-5) or not math.isclose(
            measured["volume_mm3"], meta["volume_mm3"], rel_tol=1e-5
        ):
            raise ValueError("STL round trip changed dimensions or volume")
        np.savez_compressed(root / "surface.npz", **arrays)
        report = dict(
            checked=True, geometry=meta, representation="faceted radial solid", units="mm"
        )
        for name, value in (("recipe", recipe), ("checks", report)):
            (root / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        root.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    q = sub.add_parser("suggest")
    q.add_argument("--weights", type=Path)
    choice = q.add_mutually_exclusive_group(required=True)
    choice.add_argument("--text")
    choice.add_argument("--sample", type=Path)
    b = sub.add_parser("build")
    b.add_argument("--recipe", type=Path)
    b.add_argument("--profile", choices=shapes.PROFILES)
    b.add_argument("--texture", choices=shapes.TWIST)
    for key in ("width-mm", "height-mm", "relief", "phase"):
        b.add_argument("--" + key, type=float)
    b.add_argument("--sectors", type=int)
    b.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "suggest":
        result = rank(text=args.text, sample=args.sample, weights=args.weights)
    else:
        recipe = (
            json.loads(args.recipe.read_text())
            if args.recipe
            else dict(relief=0.13, phase=0.0, sectors=24)
        )
        recipe.update(
            {
                k: v
                for k, v in vars(args).items()
                if k not in ("action", "recipe", "output") and v is not None
            }
        )
        if not {"profile", "texture", "width_mm", "height_mm"} <= recipe.keys():
            parser.error("Supply profile, texture, width and height or an existing recipe")
        result = build(recipe, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
