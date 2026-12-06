"""Screen locally reviewed Smithsonian CC0 surface scans for private geometry training."""

import argparse
import json
import os
from pathlib import Path
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation

import formacad.data.topology_intake as topology_intake_module
import formacad.data.sources as sources_module
import formacad.data.mesh_io as mesh_io_module
from formacad.data.mesh_io import check

HOST = "https://3d-api.si.edu/"
CATALOG = "https://huggingface.co/datasets/hugging-3d/smithsonian-open-access-3d"
LIMIT = 24 * 1024**2


def triangles(raw):
    check(28 <= len(raw) <= LIMIT, "invalid GLB size")
    magic, version, total, n, kind = struct.unpack_from("<4sIII4s", raw)
    check(
        (magic, version, total, kind) == (b"glTF", 2, len(raw), b"JSON")
        and n % 4 == 0
        and n <= 2**20
        and 28 + n <= total,
        "invalid GLB header",
    )
    scene = json.loads(raw[20 : 20 + n], object_pairs_hook=sources_module.unique)
    size, kind = struct.unpack_from("<I4s", raw, 20 + n)
    check(
        kind == b"BIN\0" and size % 4 == 0 and total == 28 + n + size,
        "expected one embedded binary buffer",
    )
    buf = scene["buffers"]
    check(len(buf) == 1 and "uri" not in buf[0], "external buffer")
    length = topology_intake_module.natural(buf[0]["byteLength"])
    check(0 <= size - length <= 3, "invalid buffer padding")
    check(
        len(scene["nodes"]) == len(scene["meshes"]) == 1
        and len(scene["scenes"]) == 1
        and scene["scenes"][0]["nodes"] == [0],
        "expected single root",
    )
    node = scene["nodes"][0]
    quat = np.asarray(node.pop("rotation", [0, 0, 0, 1]), dtype=float)
    check(quat.shape == (4,) and np.isclose(np.linalg.norm(quat), 1), "invalid rotation")
    local = topology_intake_module.triangles(scene, raw[28 + n : 28 + n + length], 0)
    # The shared accessor has already converted glTF Y-up coordinates to Z-up.
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation = basis @ Rotation.from_quat(quat).as_matrix() @ basis.T
    return np.ascontiguousarray(local @ rotation.T)


def simplify(tri, *, limit=mesh_io_module.MAX_FACES):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    before = mesh_io_module.inspect(tri, limit=limit)[0]
    vertices, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtk(idx.astype(np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    dec = vtk.vtkDecimatePro()
    dec.SetInputData(poly)
    dec.SetTargetReduction(max(0.0, 1 - 3000 / len(tri)))
    dec.PreserveTopologyOn()
    dec.SplittingOff()
    dec.BoundaryVertexDeletionOff()
    dec.Update()
    result = dec.GetOutput()
    v = vtk_to_numpy(result.GetPoints().GetData())
    ids = vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    reduced = v[ids].astype("<f4").astype(float)
    after = mesh_io_module.inspect(reduced)[0]
    check(
        after["faces"] <= 15000
        and 2 * before["vertices"] - before["faces"] == 2 * after["vertices"] - after["faces"]
        and abs(after["volume_mm3"] / before["volume_mm3"] - 1) < 0.06,
        "excessive simplification error",
    )
    return topology_intake_module.binary(reduced)


load = topology_intake_module.load
CLASSES = {"Gastropoda", "Bivalvia", "Anthozoa", "Echinoidea"}


# Explicit opt-in keeps archived shell-only reviews on their original policy.
NATURAL30 = frozenset(
    """
    Polychaeta Maxillopoda Malacostraca Hydrozoa Asteroidea Demospongiae Hexactinellida
    Thecostraca Insecta Trilobita Dicotyledonae Equisetopsida Ophiuroidea Merostomata
    Cephalopoda Pteridophyte Monocotyledonae Crinoidea Ichnites Actinopoda
""".split()
)


def resource(review, size):
    k = sources_module.ident(review["package_id"])
    check(re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", k), "invalid package")
    check(
        review["approved"] is True
        and re.fullmatch("[a-f0-9]{40}", review["catalog_revision"])
        and re.fullmatch("[a-f0-9]{64}", review["sha256"]),
        "unapproved or changed original",
    )
    content = review["record"]["content"]
    classes = content["indexedStructured"]["tax_class"]
    d = content["descriptiveNonRepeating"]
    policy = review.get("collection", "shell25")
    check(policy in ("shell25", "natural30"), "unsupported collection")
    if policy == "natural30":
        check(
            review.get("rights_checked") is True and review.get("role") == "training",
            "unreviewed collection",
        )
    allowed = NATURAL30 if policy == "natural30" else CLASSES
    check(
        isinstance(classes, list) and len(classes) == 1 and classes[0] in allowed,
        "unsupported collection",
    )
    package = "3d_package:" + k
    matches = [m for m in d["online_media"]["media"] if m.get("id") == package]
    check(len(matches) == 1, "ambiguous package")
    m = matches[0]
    check(
        m["type"] == "3d_voyager"
        and m["content"] == HOST + "voyager/" + package
        and m.get("usage", {}).get("access") == "CC0",
        "need per-package CC0",
    )
    url = review["mesh_url"]
    check(
        re.fullmatch(
            re.escape(HOST + "content/document/" + package + "/resources/")
            + r"[A-Za-z0-9_.%+-]+\.glb",
            url,
        ),
        "invalid source URL",
    )
    resources = [r for r in m["resources"] if r.get("url") == url]
    check(len(resources) == 1 and resources[0]["type"] == "3D mesh", "unlisted mesh")
    attrs = sources_module.unique((k, v) for a in resources[0]["attributes"] for k, v in a.items())
    check(
        attrs.get("UNITS") == "m"
        and attrs.get("FILE_TYPE") == "glb"
        and attrs.get("DRACO_COMPRESSED") is False
        and attrs.get("FILE_SIZE", size) == size,
        "unsupported metadata",
    )
    return k, classes, d, m, url


def metadata(review, original):
    k, classes, d, m, url = resource(review, len(original))
    check(sources_module.digest(original) == review["sha256"], "unapproved or changed original")
    key = "si-" + k
    evidence = json.dumps(review, sort_keys=True).encode()
    check(len(evidence) <= sources_module.LIMIT, "oversize review")
    row = dict(
        schema=sources_module.SCHEMA,
        asset_id=key,
        component_id=key,
        project_id="si-" + sources_module.digest(sources_module.text(d["record_ID"]).encode())[:24],
        project_title=sources_module.text(d["title"]["content"]),
        family_id="si-" + classes[0].lower(),
        creator_id="smithsonian-institution",
        creator_credit="Smithsonian Institution, " + sources_module.text(d["data_source"]),
        source=m["content"],
        revision=review["sha256"],
        retrieved_utc=review["retrieved_utc"],
        parent_asset_ids=[],
        path="mesh/" + key + ".stl",
        sha256=review["derived_sha256"],
        units="mm",
        scale_verified=False,
        unit_evidence="Declared metres converted to millimetres. Physical scale unverified.",
        split="train",
        status="reviewed",
        rights=dict(
            license="CC0 1.0",
            license_url=topology_intake_module.CC0,
            evidence_id=key,
            acquisition="allow",
            local_training="allow",
            local_evaluation="unknown",
            commercial_use="unknown",
            redistribution="deny",
            weight_release="deny",
        ),
        caption=None,
        intended_use="training",
        evidence=dict(
            source_sha256=review["sha256"],
            review_sha256=sources_module.digest(evidence),
            download=url,
            catalog_url=CATALOG + "/tree/" + review["catalog_revision"],
            record_id=d["record_ID"],
        ),
        changes="Static geometry only. Root rotation retained, translation omitted, Z up. VTK topology-preserving decimation to binary STL and sampled observations.",
    )
    sources_module.validate(row)
    return row, {"source.glb": original, "review.json": evidence}


def verify(batch, prefix, row, raw):
    review = json.loads(
        sources_module.blob(batch, prefix + "review.json", sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )
    expected, _ = metadata(review, sources_module.blob(batch, prefix + "source.glb", LIMIT))
    check(
        row == expected and sources_module.digest(raw) == row["sha256"],
        "changed evidence or geometry",
    )


def candidate(root, review):
    k = sources_module.ident(review["package_id"])
    original = sources_module.blob(root, "raw/" + k + ".glb", LIMIT)
    row, files = metadata(review, original)
    raw = simplify(triangles(original))
    check(sources_module.digest(raw) == row["sha256"], "different simplification")
    return row, raw, files


def prepare(root, reviews, protected, output):
    return topology_intake_module.prepare_records(
        (candidate(root, r) for r in reviews),
        protected,
        output,
        "Smithsonian Open Access, https://www.si.edu/openaccess",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "review", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protected", type=Path, nargs="+", required=True)
    a = p.parse_args()
    os.umask(0o077)
    print(
        prepare(
            a.root,
            json.loads(a.review.read_text(), object_pairs_hook=sources_module.unique),
            a.protected,
            a.output,
        )
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"prior": "topology_intake_module", "o": "sources_module", "mesh": "mesh_io_module"}
)
