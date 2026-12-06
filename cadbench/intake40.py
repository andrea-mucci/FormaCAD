"""Localize topology-sensitive refinement errors in a verified private child-label archive."""

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from . import intake39 as prev, organic16 as o
from .organic16_mesh import check
from .refine39_guard import CELLS


def flip_delta(mask):
    """Exact signed change of cubical Euler characteristic for each independent flip."""
    check(mask.ndim == 3 and mask.size and mask.dtype == bool, "expected Boolean volume")
    # Each incident cell is present if the center and every other corner are
    # occupied. Count its contribution with the center temporarily forced on.
    pad = np.pad(mask, 1)
    add = np.ones(mask.shape, dtype=np.int8)
    for sign, cells in zip((-1, 1, -1), CELLS, strict=True):
        for corners in cells:
            present = np.ones(mask.shape, dtype=bool)
            for corner in corners:
                window = tuple(slice(x, x + n) for x, n in zip(corner, mask.shape))
                present &= pad[window]
            add += sign * present.astype(np.int8)
    return np.where(mask, -add, add)


def sensitive(coarse, code):
    """Flag wrong inherited children whose isolated error changes the fine grid's Euler number."""
    fine = prev.unpack(code)
    check(coarse.dtype == bool and coarse.shape == code.shape, "incompatible parent labels")
    inherited = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    wrong = inherited != fine
    risk = wrong & (flip_delta(fine) != 0)
    material = prev.pack(risk & fine)
    void = prev.pack(risk & ~fine)
    parents = (material | void) != 0
    boundary = ndimage.binary_dilation(coarse) ^ ndimage.binary_erosion(coarse)
    return (
        material,
        void,
        dict(
            errors=int(wrong.sum()),
            missing_material=int((risk & fine).sum()),
            excess_material=int((risk & ~fine).sum()),
            parents=int(parents.sum()),
            outside_boundary=int((parents & ~boundary).sum()),
        ),
    )


def build(labels, manifest_sha256, role, output):
    """Require the independently pinned manifest digest from an intake39 replay."""
    check(not output.exists(), "choose fresh output")
    raw = o.blob(labels, "manifest.json", o.LIMIT)
    check(o.digest(raw) == manifest_sha256, "unexpected label manifest")
    meta = json.loads(raw, object_pairs_hook=o.unique)
    check(
        meta["schema"] == "formacad.private.children39.v1"
        and meta["supervision_only"] is True
        and role in ("training", "evaluation_only")
        and role == meta["role"]
        and meta["redistribution"] == meta["weight_release"] == "deny"
        and meta["rows"],
        "ineligible label release",
    )
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "risk"
        stage.mkdir(mode=0o700)
        rows = []
        for i, row in enumerate(meta["rows"]):
            key = row["geometry"]
            check(key not in seen, "duplicate geometry")
            seen.add(key)
            data = o.blob(labels, row["file"], o.LIMIT)
            check(o.digest(data) == row["sha256"], "changed child labels")
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                coarse, medium, fine = f["coarse"], f["children64"], f["children128"]
            check(medium.shape == (32,) * 3 and fine.shape == (64,) * 3, "unexpected resolution")
            arrays, counts = {}, {}
            for n, parent, code in ((64, coarse, medium), (128, prev.unpack(medium), fine)):
                material, void, counts[str(n)] = sensitive(parent, code)
                arrays[f"missing{n}"] = material
                arrays[f"excess{n}"] = void
            file = stage / f"risk-{i:05}.npz"
            np.savez_compressed(file, **arrays)
            rows.append(
                dict(
                    geometry=key,
                    license=row["license"],
                    file=file.name,
                    sha256=prev.digest(file),
                    counts=counts,
                )
            )
        o.write(
            stage / "manifest.json",
            dict(
                schema="formacad.private.risk40.v1",
                role=role,
                supervision_only=True,
                redistribution="deny",
                weight_release="deny",
                labels=manifest_sha256,
                index=meta["index"],
                credits=meta["credits"],
                policy=meta["policy"],
                rows=rows,
            ),
        )
        stage.rename(output)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--role", choices=("training", "evaluation_only"), required=True)
    os.umask(0o077)
    print(build(**vars(parser.parse_args())))
