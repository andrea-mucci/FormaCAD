"""Rebuild a generated loft after explicit dimensional edits, without another model prediction."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import formacad.models.edit_generator as edit_generator_module
import formacad.kernel.loft as loft_module
from formacad.data.sources import blob, unique
from formacad.data.mesh_io import check


def edit(r, *, height=None, opening_scale=None, floor_mm=None):
    families = loft_module.validate(r)
    check(
        r["schema"] == "formacad.loft19.v1" and len(families) <= 2,
        "expected a generated polygon loft",
    )
    outer = families[0]
    check(
        outer.shape[1] == edit_generator_module.N
        and np.allclose(
            outer, np.linalg.norm(outer, axis=2)[:, :, None] * edit_generator_module.RAYS, atol=1e-9
        ),
        "expected generated radial sections",
    )
    levels = np.array(r["levels"], dtype=float)
    h = r["height_mm"] if height is None else height
    check(math.isfinite(h) and 0.01 <= h <= 10000, "invalid height")
    idx = r["floor_index"]
    scale = None
    if len(families) == 2:
        ref = outer[idx:]
        scale = float((ref * families[1]).sum() / (ref * ref).sum())
        check(
            0 < scale < 1 and np.allclose(scale * ref, families[1], rtol=1e-9, atol=1e-9),
            "opening was independently edited",
        )
    if opening_scale is not None:
        check(
            math.isfinite(opening_scale) and 0 <= opening_scale < 1, "opening scale outside [0,1)"
        )
        scale = opening_scale
    if not scale:
        check(floor_mm is None, "a floor requires an opening")
        idx = 0
    elif floor_mm is not None:
        check(math.isfinite(floor_mm) and 0 <= floor_mm < h, "floor must be below the top")
        t = floor_mm / h
        idx = int(np.argmin(abs(levels - t)))
        if abs(levels[idx] - t) * h > 1e-9:
            idx = int(np.searchsorted(levels, t))
            f = (t - levels[idx - 1]) / (levels[idx] - levels[idx - 1])
            ring = (1 - f) * outer[idx - 1] + f * outer[idx]
            outer = np.insert(outer, idx, ring, axis=0)
            levels = np.insert(levels, idx, t)
    result = dict(
        r,
        height_mm=h,
        levels=levels.tolist(),
        floor_index=idx,
        outer=outer.tolist(),
        openings=[(scale * outer[idx:]).tolist()] if scale else [],
    )
    loft_module.validate(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("--height", type=float, help="New total height in millimetres")
    p.add_argument(
        "--opening-scale", type=float, help="Fraction of outer radii, zero fills the opening"
    )
    p.add_argument(
        "--floor-mm", type=float, help="Floor above base in millimetres, zero cuts through"
    )
    p.add_argument("--native", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    raw = blob(args.recipe.parent, args.recipe.name, 1024**2)
    r = json.loads(raw, object_pairs_hook=unique)
    result = edit(r, height=args.height, opening_scale=args.opening_scale, floor_mm=args.floor_mm)
    print(json.dumps(loft_module.export(result, args.output, args.native), indent=2))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"g": "edit_generator_module", "loft19": "loft_module"})
