"""Replay a private Git release and export exact child labels for adaptive reconstruction."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

import formacad.cli.field_generation as field_generation_module
import formacad.data.hull_intake as hull_intake_module
import formacad.data.fusion_intake as fusion_intake_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.data.paired_cuts as paired_cuts_module
import formacad.models.tool_segmentation as tool_segmentation_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check, read_mesh, targets


def cohort(root, *, train):
    """Check role and license after intake32.verify. Keep training releases homogeneous."""
    rows = list(paired_cuts_module.records(root))
    labels = set()
    seen = set()
    for row, fp in rows:
        rights = row["rights"]
        label = rights["license"]
        check(
            label in ("CC BY-SA 4.0", "CC BY 4.0", "MIT")
            and row["status"] == "reviewed"
            and row["split"] == ("train" if train else "test")
            and row["intended_use"] == ("training" if train else "evaluation_only")
            and not row["parent_asset_ids"]
            and rights["acquisition"]
            == rights["local_training" if train else "local_evaluation"]
            == "allow"
            and rights["redistribution"] == rights["weight_release"] == "deny",
            "ineligible record",
        )
        check(fp not in seen, "duplicate geometry")
        seen.add(fp)
        labels.add(label)
    check(rows and (not train or len(labels) == 1), "use separate training releases per license")
    if not train:
        for key in ("project_id", "creator_id"):
            check(len({row[key] for row, _ in rows}) == len(rows), "repeated evaluation group")
    return rows


def raster(tri, center, span, side, *, fallback=None):
    """Preserve ordinary parity. Break exact scan ties only with cross-axis agreement."""
    try:
        return field_generation_module.raster(tri, center, span, side)
    except ValueError as exc:
        if str(exc) != "unpaired surface crossings":
            raise
    # Resolve points exactly on the surface consistently in world coordinates.
    # Offset by under one millionth of a voxel, then require identical labels
    # for at least two orthogonal scan directions in the original ZXY frame.
    span = np.broadcast_to(span, (3,))
    shifted = np.asarray(center) + np.array([1.0, 1.31, 1.79]) * (span * 1e-7 / side)
    masks = []
    for axes in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        try:
            mask = field_generation_module.raster(
                tri[..., list(axes)], shifted[list(axes)], span[list(axes)], side
            )
        except ValueError as exc:
            if str(exc) != "unpaired surface crossings":
                raise
            continue
        masks.append(mask.transpose(np.argsort(axes)))
    check(
        len(masks) >= 2 and all(np.array_equal(masks[0], m) for m in masks[1:]),
        "inconsistent parity fallback",
    )
    if fallback is not None:
        fallback.append(side)
    return masks[0]


def pack(mask):
    """Each byte represents the eight children. Bit index is 4*dz + 2*dx + dy."""
    check(
        mask.ndim == 3 and mask.dtype == bool and all(n and n % 2 == 0 for n in mask.shape),
        "expected even Boolean grid",
    )
    z, x, y = (n // 2 for n in mask.shape)
    blocks = mask.reshape(z, 2, x, 2, y, 2).transpose(0, 2, 4, 1, 3, 5)
    return np.packbits(blocks.reshape(z, x, y, 8), axis=-1, bitorder="little")[..., 0]


def unpack(code):
    check(code.ndim == 3 and code.size and code.dtype == np.uint8, "expected child bytes")
    z, x, y = code.shape
    bits = np.unpackbits(code[..., None], axis=-1, bitorder="little")
    return (
        bits.reshape(z, x, y, 2, 2, 2)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(2 * z, 2 * x, 2 * y)
        .astype(bool)
    )


def audit(coarse, code):
    """Find fine corrections invisible to a six-neighbor boundary gate on perfect coarse labels."""
    check(coarse.dtype == bool and coarse.shape == code.shape, "incompatible labels")
    fine = unpack(code)
    mismatch = code != np.where(coarse, 255, 0)
    gate = ndimage.binary_dilation(coarse) ^ ndimage.binary_erosion(coarse)
    gated = unpack(np.where(gate, code, coarse.astype(np.uint8) * 255))
    return dict(
        parents=int(coarse.size),
        boundary=int(gate.sum()),
        corrections=int(mismatch.sum()),
        missed=int((mismatch & ~gate).sum()),
        missed_children=int((gated != fine).sum()),
        coarse=fusion_intake_module.betti(coarse),
        gated=fusion_intake_module.betti(gated),
        fine=fusion_intake_module.betti(fine),
    )


def build(root, evidence, policy, protected, role, output):
    check(protected and not output.exists(), "supply history and fresh output")
    paths = [*protected, root / "bounded"]
    indexes = hull_intake_module.indexes(paths)
    check(len(indexes) == len(set(indexes)), "repeated history")
    train = role == "training"
    count = hull_intake_module.verify(
        root, role, protected, evidence, policy=tool_segmentation_module.read(policy)
    )
    rows = cohort(root, train=train)
    check(len(rows) == count, "incomplete cohort")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "labels"
        stage.mkdir(mode=0o700)
        records = []
        for row, fp in rows:
            tri = read_mesh(sources_module.asset(root, row, sources_module.LIMIT), ".stl")
            meta, arrays = targets(tri)
            check(meta["normalized_sha256"] == fp, "geometry changed")
            center, span = observations_module.frame(arrays)[3:]
            fallback = []
            masks = [raster(tri, center, span, n, fallback=fallback) for n in (32, 64, 128)]
            a, b = map(pack, masks[1:])
            file = stage / f"labels-{len(records):05}.npz"
            np.savez_compressed(file, coarse=masks[0], children64=a, children128=b)
            records.append(
                dict(
                    asset=row["asset_id"],
                    geometry=fp,
                    fallback=fallback,
                    license=row["rights"]["license"],
                    file=file.name,
                    sha256=digest(file),
                    source=[1, 1 - (2 * meta["vertices"] - meta["faces"]) // 4, 0],
                    to64=audit(masks[0], a),
                    to128=audit(masks[1], b),
                )
            )
        check(indexes == hull_intake_module.indexes(paths), "history changed")
        sources_module.write(
            stage / "manifest.json",
            dict(
                schema="formacad.private.children39.v1",
                role=role,
                supervision_only=True,
                redistribution="deny",
                weight_release="deny",
                protected=indexes[:-1],
                index=indexes[-1],
                credits=digest(root / "CREDITS.txt"),
                policy=digest(policy),
                rows=records,
            ),
        )
        stage.rename(output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "evidence", "policy", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--role", choices=("training", "evaluation_only"), required=True)
    os.umask(0o077)
    print(build(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate26": "field_generation_module",
        "intake32": "hull_intake_module",
        "intake38": "fusion_intake_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "pairs33": "paired_cuts_module",
        "segment35": "tool_segmentation_module",
    },
)
