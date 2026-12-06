"""Local occupancy with an explicit count of available registered depth cameras."""

import numpy as np
import torch
from torch import nn

import formacad.models.section_field as section_field_module
import formacad.models.spatial_field as spatial_field_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.field37.v1"


def model(base=None):
    net = spatial_field_module.Model()
    net[0] = nn.Linear(spatial_field_module.WIDTH + 1, 64)
    if base is not None:
        # Preserve every original logit before learning the missing-camera correction.
        state = base.state_dict()
        state["0.weight"] = nn.functional.pad(state["0.weight"], (0, 1))
        net.load_state_dict(state)
    return net


def evidence(points, normals, cameras, queries):
    """Use unit-box coordinates, outward unit normals and X/Y/Z planes or None.

    Each square depth image is indexed in increasing order of the two other
    axes. Minus infinity denotes an observed empty ray. None hides a whole
    camera and contributes no free-space evidence.
    """
    p, n, q = (np.asarray(x, dtype=float) for x in (points, normals, queries))
    check(
        p.ndim == 2 and p.shape[1] == 3 and p.shape == n.shape and 20 <= len(p) <= 65536,
        "invalid oriented samples",
    )
    check(
        q.ndim == 2 and q.shape[1] == 3 and 0 < len(q) <= spatial_field_module.CHUNK,
        "invalid query batch",
    )
    check(
        np.isfinite(p).all()
        and np.isfinite(q).all()
        and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)
        and ((q >= 0) & (q <= 1)).all(),
        "invalid coordinates or normals",
    )
    check(len(cameras) == 3, "expected three camera slots")
    planes = []
    count = 0
    for image in cameras:
        if image is None:
            # Beyond the box and the clipped depth range, even after min/max filtering.
            planes.append(np.full((3, 3), 2.0))
            continue
        a = np.asarray(image, dtype=float)
        check(
            a.ndim == 2
            and 1 <= len(a) <= 1024
            and a.shape[1] == len(a)
            and (np.isfinite(a) | np.isneginf(a)).all(),
            "invalid camera",
        )
        planes.append(a)
        count += 1
    x = spatial_field_module.evidence(p, n, planes, q)
    check(np.isfinite(x).all(), "nonfinite evidence")
    return np.column_stack((x, np.full(len(q), count / 3, dtype=np.float32)))


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA and state.get("private") is True, "wrong field checkpoint")
    net = model()
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def predict(net, points, normals, cameras, side=32):
    """Advisory probabilities in Z,X,Y order. No topology or edit guarantee."""
    check(type(side) is int and side in (32, 64), "expected side 32 or 64")
    q = section_field_module.grid(side).reshape(-1, 3)
    parts = []
    for i in range(0, len(q), spatial_field_module.CHUNK):
        x = evidence(points, normals, cameras, q[i : i + spatial_field_module.CHUNK])
        parts.append(net(torch.from_numpy(x)).sigmoid().numpy())
    result = np.concatenate(parts).reshape((side,) * 3)
    check(np.isfinite(result).all(), "nonfinite prediction")
    return result


def export(weights, observations, output, side=32):
    """Read an already registered partial capture without requiring absent views."""
    from formacad.data.sources import digest

    with np.load(observations, allow_pickle=False) as data:
        required = {"points", "normals", "center_mm", "span_mm"}
        optional = {f"depth_{axis}" for axis in "xyz"}
        check(
            required <= set(data.files) <= required | optional
            and len(set(data.files)) == len(data.files),
            "invalid capture fields",
        )
        center, span = (np.asarray(data[k], float) for k in ("center_mm", "span_mm"))
        check(
            center.shape == span.shape == (3,)
            and np.isfinite([center, span]).all()
            and (span > 0).all(),
            "invalid registration",
        )
        cameras = [data.get(f"depth_{axis}") for axis in "xyz"]
        probability = predict(load(weights), data["points"], data["normals"], cameras, side)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            probability_zxy=probability,
            center_mm=center,
            span_mm=span,
            available_xyz=[v is not None for v in cameras],
            weights_sha256=digest(weights.read_bytes()),
            advisory_only=True,
        )


if __name__ == "__main__":
    import argparse
    import os
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "observations", "output"):
        parser.add_argument(key, type=Path, required=True)
    parser.add_argument("--side", type=int, choices=(32, 64), default=32)
    os.umask(0o077)
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"field26": "section_field_module", "field27": "spatial_field_module"}
)
