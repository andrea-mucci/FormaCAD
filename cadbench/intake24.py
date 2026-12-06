"""Prepare private, reviewed CC0 glTF geometry without fetching any scene resources."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

from . import intake22 as prior, intake23, organic16 as o, organic16_mesh as mesh
from .organic16_mesh import check

CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
SITE = "https://polyhaven.com/"
FILES = "https://dl.polyhaven.org/file/ph-assets/Models/gltf/"


def natural(value):
    check(type(value) is int and value >= 0, "expected unsigned integer")
    return value


def get(seq, index):
    check(natural(index) < len(seq), "out-of-range glTF reference")
    return seq[index]


def accessor(scene, raw, index, positions):
    a = get(scene["accessors"], index)
    view = get(scene["bufferViews"], a["bufferView"])
    kind = a["componentType"]
    check(kind in ((5126,) if positions else (5121, 5123, 5125)), "unsupported component")
    check(
        a["type"] == ("VEC3" if positions else "SCALAR")
        and not a.get("normalized")
        and "sparse" not in a
        and view["buffer"] == 0
        and not view.get("extensions"),
        "unsupported accessor",
    )
    dt = np.dtype({5126: "<f4", 5121: "u1", 5123: "<u2", 5125: "<u4"}[kind])
    n = natural(a["count"])
    start = natural(view.get("byteOffset", 0))
    length = natural(view["byteLength"])
    off = natural(a.get("byteOffset", 0))
    cols = 3 if positions else 1
    width = dt.itemsize * cols
    stride = natural(view.get("byteStride", width))
    check(
        0 < n <= mesh.MAX_FACES * 3
        and width <= stride <= 252
        and not stride % dt.itemsize
        and not (start + off) % dt.itemsize
        and start + length <= len(raw)
        and off + (n - 1) * stride + width <= length,
        "invalid accessor bounds",
    )
    return np.ndarray((n, cols), dt, raw, start + off, (stride, dt.itemsize))


def triangles(scene, raw, node):
    """Read a standalone root in its local frame. Ignore placement translations."""
    check(
        scene["asset"]["version"] == "2.0"
        and not scene.get("extensionsRequired")
        and not scene.get("animations")
        and len(scene["buffers"]) == 1
        and scene["buffers"][0]["byteLength"] == len(raw),
        "unsupported scene",
    )
    roots = get(scene["scenes"], scene.get("scene", 0))["nodes"]
    obj = get(scene["nodes"], node)
    check(
        node in roots and set(obj) <= {"name", "mesh", "translation", "extras"}, "need static root"
    )
    model = get(scene["meshes"], obj["mesh"])
    parts = model["primitives"]
    check(1 <= len(parts) <= 64 and "weights" not in model, "unsupported mesh")
    out = []
    count = 0
    for part in parts:
        check(
            part.get("mode", 4) == 4 and "targets" not in part and not part.get("extensions"),
            "need plain indexed triangles",
        )
        v = accessor(scene, raw, part["attributes"]["POSITION"], True)
        ids = accessor(scene, raw, part["indices"], False)
        count += len(ids)
        check(
            count <= 3 * mesh.MAX_FACES and not len(ids) % 3 and ids.max() < len(v),
            "invalid indices",
        )
        out.append(v[ids.reshape(-1, 3)])
    return np.ascontiguousarray(
        np.concatenate(out)[:, :, [0, 2, 1]].astype(float) * [1000, -1000, 1000]
    )


def binary(tri):
    mesh.inspect(tri)
    data = np.zeros(
        len(tri), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
    )
    data["vertices"] = tri
    return bytes(80) + struct.pack("<I", len(tri)) + data.tobytes()


def candidate(root, review):
    k = o.ident(review["asset"])
    node = natural(review["node"])
    check(
        review.get("approved") is True
        and review.get("license") == CC0
        and review.get("license_source") == SITE + "license",
        "review CC0 and source first",
    )
    evidence = o.blob(root, k + "/evidence.json", 16384)
    check(o.digest(evidence) == review["evidence_sha256"], "changed review evidence")
    ev = json.loads(evidence, object_pairs_hook=o.unique)
    check(
        ev["asset"] == k
        and isinstance(ev["authors"], dict)
        and ev["authors"]
        and re.fullmatch("[a-f0-9]{40}", ev["revision"]),
        "invalid catalog evidence",
    )
    files = {"evidence.json": evidence}
    for field, name, limit in [("scene", "scene.gltf", 2**20), ("buffer", "mesh.bin", 32 * 2**20)]:
        raw = o.blob(root, k + "/" + name, limit)
        ref = ev[field]
        check(
            re.fullmatch(
                re.escape(FILES) + r"[1248]k/" + re.escape(k) + r"/[A-Za-z0-9_.-]+", ref["url"]
            )
            and len(raw) == ref["size"]
            and hashlib.md5(raw).hexdigest() == ref["md5"]
            and o.digest(raw) == review[field + "_sha256"],
            "changed source file",
        )
        files[name] = raw
    scene = json.loads(files["scene.gltf"], object_pairs_hook=o.unique)
    check(scene["buffers"][0]["uri"] == ev["buffer"]["url"].split("/")[-1], "unexpected buffer")
    raw = binary(triangles(scene, files["mesh.bin"], node))
    key = o.ident(f"ph-{k}-{node}")
    authors = ", ".join(sorted(map(o.text, ev["authors"])))
    rights = dict(
        license="CC0 1.0",
        license_url=CC0,
        evidence_id=key,
        acquisition="allow",
        local_training="allow",
        local_evaluation="unknown",
        commercial_use="unknown",
        redistribution="deny",
        weight_release="deny",
    )
    row = dict(
        schema=o.SCHEMA,
        asset_id=key,
        project_id="ph-" + k,
        project_title=o.text(ev["name"]),
        component_id=key,
        family_id=o.ident(review["family"]),
        creator_credit=authors,
        creator_id="ph-" + o.digest(prior.credit(authors).encode())[:24],
        source=SITE + "a/" + k,
        revision=ev["revision"],
        retrieved_utc=review["retrieved_utc"],
        parent_asset_ids=[],
        path="mesh/" + key + ".stl",
        sha256=o.digest(raw),
        units="mm",
        scale_verified=False,
        unit_evidence="glTF metres converted to millimetres. Physical size unverified.",
        split="train",
        status="reviewed",
        rights=rights,
        caption=None,
        intended_use="training",
        evidence=dict(catalog=ev, review=review, source_sha256=review["buffer_sha256"]),
        changes=f"Static root {node} in local coordinates. Translation omitted. Y-up to Z-up. Geometry only, binary STL and sampled observations.",
    )
    o.validate(row)
    return row, raw, files


def exclusions(roots, *, metadata=None):
    from .catalog26 import aliases

    check(roots, "need all previous training and evaluation indexes")
    blocked = set()
    signatures = []
    for item, raw in prior.transfer18.records(roots):
        row = item["provenance"]
        if metadata is not None:
            metadata.append(item["mesh"])
        blocked.update(
            prior.tags(row, item["mesh"]["normalized_sha256"])
            | prior.identities(row)
            | aliases(row)
        )
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            signatures.append(prior.describe(arrays["points_mm"]))
    check(signatures, "empty exclusion set")
    return blocked, signatures


def candidates(root, reviews, commons):
    for review in reviews:
        row, raw, files = candidate(root, review)
        yield row, raw, files
    if commons:
        pages = json.loads(
            o.blob(commons, "historical-evidence.json", o.LIMIT), object_pairs_hook=o.unique
        )
        for key, row in o.inventory(commons / "inventory.jsonl").items():
            raw, original = prior.checked_bytes(commons, row, pages[key])
            yield (
                row,
                raw,
                dict(original=original, **{"page.json": json.dumps(pages[key]).encode()}),
            )


def prepare(root, reviews, protected, output, commons=None):
    return prepare_records(
        candidates(root, reviews, commons),
        protected,
        output,
        "Poly Haven assets via its public API. https://polyhaven.com/license",
    )


def prepare_records(records, protected, output, credit):
    from . import topology23 as t, observations23

    check(not output.exists(), "choose fresh destination")
    from .catalog26 import aliases, conflicts
    from .catalog27 import component_group

    metadata = []
    blocked, signatures = exclusions(protected, metadata=metadata)
    indexes = [o.digest((r / "index.jsonl").read_bytes()) for r in protected]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "batch"
        release = stage / "release"
        train = stage / "train"
        train.mkdir(parents=True)
        (release / "mesh").mkdir(parents=True)
        rows = {}
        labels = {}
        sources = {}
        features = []
        excluded = []
        credits = [
            "Private training only. Keep all source evidence and credit records.",
            credit,
            "",
        ]
        seen = set()
        groups = {}
        for row, raw, files in records:
            key = row["asset_id"]
            check(key not in seen, "duplicate candidate")
            seen.add(key)
            tri = o.read_mesh(raw, ".stl")
            meta, arrays = mesh.targets(tri)
            sig = prior.describe(arrays["points_mm"])
            own = prior.tags(row, meta["normalized_sha256"])
            identities = prior.identities(row) | aliases(row)
            for name in row["evidence"].get("catalog", {}).get("authors", {}):
                identities.add(("credit", prior.credit(name)))
            overlap = (own | identities) & blocked
            group = component_group(row)
            component = row["evidence"].get("reviewed_component")
            if group in groups and component not in groups[group]:
                # The first accepted sibling already passed the historical
                # project/source screen. Never waive byte, shape or author hits.
                overlap.discard(("project", row["project_id"]))
                overlap.discard(("source", row["source"]))
            if overlap or conflicts(row, meta, sig, metadata, signatures):
                excluded.append(key)
                continue
            if group is not None:
                groups.setdefault(group, set()).add(component)
            blocked.update(own)
            metadata.append(meta)
            signatures.append(sig)
            rows[key] = row
            sources[key] = row["evidence"]
            (release / row["path"]).write_bytes(raw)
            evidence = release / "original" / key
            evidence.mkdir(parents=True)
            for name, data in files.items():
                (evidence / name).write_bytes(data)
            labels[key] = dict(**intake23.topology(tri), profiles=t.reference(tri))
            features.append([t.observe(tri), observations23.features(arrays)])
            credits.extend(
                [
                    key,
                    row["project_title"],
                    row["creator_credit"],
                    row["source"],
                    row["revision"],
                    row["rights"]["license_url"],
                    row["changes"],
                    "",
                ]
            )
        check(rows, "no eligible geometry")
        (release / "inventory.jsonl").write_text(
            "".join(json.dumps(v, sort_keys=True) + "\n" for v in rows.values())
        )
        (release / "CREDITS.txt").write_text("\n".join(credits))
        o.write(release / "SOURCES.json", sources)
        o.build(release / "inventory.jsonl", release / "bounded")
        check(
            sum(1 for _ in prior.transfer18.records([release / "bounded"])) == len(rows),
            "quarantined mesh",
        )
        path = train / "profiles.npz"
        np.savez_compressed(
            path,
            features=np.stack(features),
            labels=np.array([labels[k]["profiles"] for k in rows]),
        )
        o.write(
            train / "manifest.json",
            dict(
                schema="formacad.private.sections24.v1",
                ids=list(rows),
                protected_indexes=indexes,
                excluded=excluded,
                labels=labels,
                sha256=o.digest(path.read_bytes()),
                inventory_sha256=o.digest_lines(rows),
            ),
        )
        load(stage, protected)
        stage.rename(output)
    return dict(accepted=len(rows), excluded=len(excluded))


def load(batch, protected):
    m = json.loads(o.blob(batch, "train/manifest.json", o.LIMIT), object_pairs_hook=o.unique)
    roots = {o.digest((r / "index.jsonl").read_bytes()) for r in protected}
    check(roots and roots == set(m["protected_indexes"]), "different exclusion set, rebuild intake")
    rows = o.inventory(batch / "release/inventory.jsonl")
    check(
        m["schema"] == "formacad.private.sections24.v1"
        and list(rows) == m["ids"]
        and o.digest_lines(rows) == m["inventory_sha256"]
        and set(rows) == set(m["labels"]),
        "changed inventory",
    )
    for row in rows.values():
        o.validate(row)
        check(
            row["split"] == "train"
            and row.get("intended_use") == "training"
            and row["rights"]["redistribution"] == row["rights"]["weight_release"] == "deny",
            "private training only",
        )
        mesh_bytes = o.asset(batch / "release", row, o.LIMIT)
        key = row["asset_id"]
        prefix = "release/original/" + key + "/"
        ev = row["evidence"]
        if key.startswith("web27-"):
            from . import catalog27

            catalog27.verify(batch, prefix, row, mesh_bytes)
        elif key.startswith("web26-"):
            from . import catalog26

            catalog26.verify(batch, prefix, row, mesh_bytes)
        elif key.startswith("si-") and ev.get("conversion_schema") == "formacad.private.scan28.v1":
            from . import catalog28

            catalog28.verify(batch, prefix, row, mesh_bytes)
        elif key.startswith("si-"):
            from . import intake25

            intake25.verify(batch, prefix, row, mesh_bytes)
        elif key.startswith("ph-"):
            review = ev["review"]
            check(
                review["approved"] is True
                and review["license"] == row["rights"]["license_url"] == CC0
                and review["license_source"] == SITE + "license",
                "changed CC0 review",
            )
            for field, name in [
                ("evidence", "evidence.json"),
                ("scene", "scene.gltf"),
                ("buffer", "mesh.bin"),
            ]:
                raw = o.blob(batch, prefix + name, 32 * 2**20)
                check(o.digest(raw) == review[field + "_sha256"], "changed original")
                if field == "evidence":
                    check(
                        json.loads(raw, object_pairs_hook=o.unique) == ev["catalog"],
                        "changed catalog",
                    )
        else:
            page = json.loads(
                o.blob(batch, prefix + "page.json", o.LIMIT), object_pairs_hook=o.unique
            )
            image = prior.permission(row, page)
            original = o.blob(batch, prefix + "original", 40 * 2**20)
            check(
                o.digest(original) == ev["source_sha256"]
                and hashlib.sha1(original).hexdigest() == image["sha1"],
                "changed Commons source",
            )
        check(mesh_bytes, "missing derived mesh")
    raw = o.blob(batch, "train/profiles.npz", o.LIMIT)
    check(o.digest(raw) == m["sha256"], "changed training data")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        x, y = z["features"], z["labels"]
    check(
        x.shape == (len(rows), 2, 2, 8, 18)
        and np.isfinite(x).all()
        and y.shape == (len(rows), 8, 2)
        and y.dtype.kind in "iu"
        and (y >= 0).all()
        and (y <= 3).all()
        and y.tolist() == [m["labels"][k]["profiles"] for k in rows],
        "invalid observations",
    )
    return x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--commons", type=Path)
    p.add_argument("--protected", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    print(
        prepare(
            a.root,
            json.loads(a.review.read_text(), object_pairs_hook=o.unique),
            a.protected,
            a.output,
            a.commons,
        )
    )
