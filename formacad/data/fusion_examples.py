"""Shared observations for private real meshes and generated solids."""

import formacad.data.profile_examples as profile_examples_module
import numpy as np
from scipy import ndimage

import formacad.models.section_field as section_field_module
import formacad.models.train_section_field as train_section_field_module
import formacad.models.train_spatial_field as train_spatial_field_module
import formacad.models.edit_field as edit_field_module
import formacad.models.train_edit_field as train_edit_field_module
import formacad.cli.field_generation as field_generation_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.models.tool_segmentation as tool_segmentation_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check, targets

CONDITIONS = ("full", "sparse", "x", "y", "z", "points")
KEEP = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
Q = section_field_module.grid().reshape(-1, 3)


def synthetic(index, test):
    rng = np.random.default_rng([38, int(test), index])
    solid = (
        train_spatial_field_module.thin(rng)
        if index % 3 == 2
        else train_section_field_module.geometry(rng, index % 3)
    )
    y = solid(Q).reshape((32,) * 3)
    fp = sources_module.digest(np.packbits(y).tobytes())
    return (*train_section_field_module.sensors(solid, rng, 2048), np.zeros(3), np.ones(3)), y, fp


def real(root, row, fp, *, raster=field_generation_module.raster):
    tri = profile_examples_module.triangles(root, row)
    meta, arrays = targets(tri)
    check(meta["normalized_sha256"] == fp, "changed source mesh")
    obs = observations_module.frame(arrays)
    return obs, raster(tri, *obs[3:], 32), fp


def encode(points, normals, cameras):
    # Reuse validated tangent estimates. Keep camera identity for the spatial encoder.
    x = np.concatenate(
        [edit_field_module.evidence(points, normals, cameras, q) for q in np.split(Q, 2)]
    )
    rays = []
    for axis, a in enumerate(cameras):
        if a is None:
            rays.append(np.full((len(Q), 3), 5.0))
            continue
        a = np.asarray(a, float)
        ij = tuple((np.delete(Q, axis, 1) * len(a)).astype(int).T)
        rays.append(
            np.stack(
                [
                    np.clip(v[ij] - Q[:, axis], -0.25, 0.25) * 20
                    for v in (a, ndimage.minimum_filter(a, 3), ndimage.maximum_filter(a, 3))
                ],
                1,
            )
        )
    return np.delete(x, np.s_[13:24], 1)[:, :-1], np.stack(rays, 1).astype(np.float32)


def inputs(points, rays, keep):
    """Recover the exact Gen-37 features plus three axis-specific rays and their masks."""
    d = np.where(keep[:, None], rays, np.float32(5))
    camera = np.column_stack(
        ((d[:, :, 0] >= 0).all(1), abs(d[:, :, 0]).min(1), np.sort(d, axis=1).reshape(len(d), 9))
    )
    mask = np.broadcast_to(keep, (len(d), 3))
    return np.column_stack(
        (points[:, :13], camera, points[:, 13:], mask.mean(1), d.reshape(len(d), 9), mask)
    ).astype(np.float32)


def cache(job, *, raster=field_generation_module.raster, allow_full=False):
    directory, source, args = job
    obs, y, fp = synthetic(*args) if source == "generated" else real(*args, raster=raster)
    check(y.shape == (32,) * 3 and y.any() and (allow_full or not y.all()), "invalid training grid")
    views = dict(train_edit_field_module.cases(obs, int(fp[:16], 16)))
    clean, rays = encode(*views["full"])
    noisy, _ = encode(*views["sparse"])
    path = directory / (fp + ".npz")
    with path.open("xb") as f:
        np.savez(
            f, clean=clean, noisy=noisy, rays=rays, truth=y.astype(bool), center=obs[3], span=obs[4]
        )
    return dict(
        key=fp,
        grid=sources_module.digest(np.packbits(y).tobytes()),
        sha256=sources_module.digest(path.read_bytes()),
    )


def read(directory, row):
    path = directory / (row["key"] + ".npz")
    check(sources_module.digest(path.read_bytes()) == row["sha256"], "changed feature cache")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def view(data, condition):
    return inputs(
        data["clean" if condition == "full" else "noisy"],
        data["rays"],
        KEEP[CONDITIONS.index(condition)],
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field26": "section_field_module",
        "field26_train": "train_section_field_module",
        "field27_train": "train_spatial_field_module",
        "field37": "edit_field_module",
        "field37_train": "train_edit_field_module",
        "generate26": "field_generation_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "s": "tool_segmentation_module",
    },
)
