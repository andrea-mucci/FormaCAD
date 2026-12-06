"""Audit or extract positive, separately labelled 3MF component instances offline."""

import argparse
from collections import Counter
from io import BytesIO
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from . import inventory16 as inv, organic16 as org, organic16_mesh as mesh
from .inventory16 import CORE, check

CONFIG = "metadata/model_settings.config"
PRODUCTION = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
LICENSES = {
    "cc0": "cc0-1.0",
    "cc0 1.0": "cc0-1.0",
    "cc0-1.0": "cc0-1.0",
    "cc by 4.0": "cc-by-4.0",
    "cc-by-4.0": "cc-by-4.0",
    "by-4.0": "cc-by-4.0",
}
MAX_VISITS = 4096
MAX_INSTANCES = 256


def open_package(raw):
    check(len(raw) <= inv.LIMIT, "package too large")
    files = inv.archive(raw, [inv.TOTAL])
    models = [k for k in files if k.endswith(".model")]
    check(0 < len(models) <= 16, "missing or excessive model parts")
    # Bound total tree size even when XML uses many tiny elements across files.
    check(
        sum(len(files[k][1]) for k in [*models, CONFIG] if k in files) <= inv.LIMIT,
        "combined model XML too large",
    )
    trees = {}
    nodes = 0
    for k in [*models, CONFIG]:
        if k in files:
            node = inv.xml(files[k][1])
            nodes += sum(1 for _ in node.iter())
            check(nodes <= 400000, "combined XML element limit")
            trees[k] = node
    return files, trees


def signals(trees):
    """Expose coarse review signals without copying embedded creator or project text."""
    licenses = set()
    attribution = False
    for tree in trees.values():
        for m in tree.iter():
            if m.tag not in (CORE + "metadata", "metadata"):
                continue
            key = m.get("name", m.get("key", "")).casefold().split(":")[-1]
            value = (m.get("value") or m.text or "").strip().casefold()
            if value and key in ("license", "licence", "licenseterms"):
                licenses.add(
                    LICENSES.get(
                        value, "restricted" if "nc" in value or "nd" in value else "unknown"
                    )
                )
            if value and key in ("copyright", "rights", "attribution", "licenseurl", "licenceurl"):
                attribution = True
    cfg = trees.get(CONFIG)
    roles = (
        Counter(p.get("subtype", "missing") for p in cfg.iter("part")) if cfg is not None else {}
    )
    return dict(
        embedded_licenses=sorted(licenses),
        attribution_requires_review=attribution,
        roles=dict(roles),
        training_approved=False,
    )


def audit(path):
    path = Path(path)
    raw = org.blob(path.parent, path.name, inv.LIMIT)
    _, trees = open_package(raw)
    return dict(sha256=org.digest(raw), **signals(trees))


def relationships(files):
    """Use the package start relationship and require declared cross-part dependencies."""
    refs = {}
    for name, (_, raw) in files.items():
        if not name.endswith(".rels"):
            continue
        if name == "_rels/.rels":
            owner = ""
        else:
            prefix, sep, end = name.rpartition("/_rels/")
            check(sep and end.endswith(".model.rels"), "unsupported relationship owner")
            owner = prefix + "/" + end.removesuffix(".rels")
        root = inv.xml(raw)
        check(root.tag == REL + "Relationships", "unknown relationships")
        refs[owner] = []
        ids = set()
        for r in root:
            rid = r.get("Id")
            check(
                r.tag == REL + "Relationship"
                and rid
                and rid not in ids
                and r.get("TargetMode", "Internal") == "Internal",
                "external or invalid relationship",
            )
            ids.add(rid)
            if r.get("Type") == MODEL_REL:
                target = inv.target_part(owner, r.get("Target", ""))
                check(target in files, "dangling relationship")
                refs[owner].append(target)
    check(len(refs.get("", [])) == 1, "expected one start part")
    return refs


def positive_roles(cfg):
    check(cfg is not None and cfg.tag == "config", "missing explicit part roles")
    for node in cfg.iter():
        check(
            node.tag
            in (
                "config",
                "object",
                "part",
                "metadata",
                "mesh_stat",
                "plate",
                "model_instance",
                "assemble",
                "assemble_item",
            ),
            "unsupported role configuration",
        )
        if node.tag == "part":
            check(set(node.attrib) == {"id", "subtype"}, "ambiguous part attributes")
        if node.tag == "object":
            check(set(node.attrib) == {"id"}, "ambiguous object attributes")
    roles = {}
    for obj in cfg.findall("object"):
        key = inv.integer(obj.get("id"))
        check(key not in roles, "duplicate role owner")
        parts = roles[key] = set()
        for p in obj.findall("part"):
            oid = inv.integer(p.get("id"))
            check(
                oid not in parts and p.get("subtype") == "normal_part",
                "negative, ambiguous or unsupported role",
            )
            parts.add(oid)
        check(parts, "missing part roles")
    check(
        sum(map(len, roles.values())) == sum(1 for _ in cfg.iter("part"))
        and not list(cfg.iter("volume")),
        "ambiguous part declarations",
    )
    check(
        not any(
            m.get("key", "").casefold() in ("modifier", "volume_type", "subtype", "part_type")
            for m in cfg.iter("metadata")
        ),
        "conflicting role metadata",
    )
    return roles


def matrix(e, transform):
    check(e.get("printable", "true") in ("1", "true"), "nonprintable or ambiguous item")
    a = np.eye(4)
    a[:, :3] = np.asarray(transform).reshape(4, 3)
    check(
        np.abs(a).max() <= 1e6 and abs(np.linalg.det(a[:3, :3])) > 1e-12,
        "singular or excessive transform",
    )
    return a


def children(node, tag):
    return node.findall(CORE + tag)


def one(node, tag):
    rows = children(node, tag)
    check(len(rows) == 1, "missing or duplicate " + tag)
    return rows[0]


def discard_colors(root):
    """Accept only simple object display colors. Validate references before dropping them."""
    resources = one(root, "resources")
    material = "{http://schemas.microsoft.com/3dmanufacturing/material/2015/02}"
    groups = {}
    for group in resources.findall(material + "colorgroup"):
        key = inv.integer(group.get("id"))
        check(
            key > 0 and key not in groups and len(group) > 0 and set(group.attrib) == {"id"},
            "invalid color group",
        )
        check(
            all(
                c.tag == material + "color"
                and not len(c)
                and set(c.attrib) == {"color"}
                and re.fullmatch(r"#[a-fA-F0-9]{6}([a-fA-F0-9]{2})?", c.get("color", ""))
                for c in group
            ),
            "invalid color",
        )
        groups[key] = len(group)
        resources.remove(group)
    for obj in children(resources, "object"):
        check(inv.integer(obj.get("id")) not in groups, "duplicate resource ID")
        if "pid" in obj.attrib:
            key = inv.integer(obj.attrib.pop("pid"))
            index = inv.integer(obj.attrib.pop("pindex", None))
            check(key in groups and index < groups[key], "unknown object color")

        for triangle in obj.iter(CORE + "triangle"):
            if "pid" in triangle.attrib:
                key = inv.integer(triangle.attrib.pop("pid"))
                index = inv.integer(triangle.attrib.pop("p1", None))
                check(key in groups and index < groups[key], "unknown face color")


def read_model(raw, root):
    check(root.tag == CORE + "model", "unsupported model")
    if root.get("requiredextensions"):
        names = {}
        for event, pair in ET.iterparse(BytesIO(raw), events=("start-ns", "start")):
            if event == "start":
                break
            names[pair[0]] = pair[1]
        check(
            all(
                names.get(prefix) == PRODUCTION for prefix in root.get("requiredextensions").split()
            ),
            "unsupported required extension",
        )
    discard_colors(root)
    allowed = {
        "model": {"metadata", "resources", "build"},
        "resources": {"object"},
        "object": {"components", "mesh"},
        "components": {"component"},
        "build": {"item"},
        "mesh": {"vertices", "triangles"},
        "vertices": {"vertex"},
        "triangles": {"triangle"},
    }
    attrs = {
        "model": {"unit", "requiredextensions", "{http://www.w3.org/XML/1998/namespace}lang"},
        "metadata": {"name", "preserve", "type"},
        "object": {"id", "type", "name", "partnumber"},
        "vertex": set("xyz"),
        "triangle": {"v1", "v2", "v3"},
        "item": {"objectid", "printable", "transform", "partnumber"},
        "component": {"objectid", "transform", "{" + PRODUCTION + "}path"},
    }
    for e in root.iter():
        tag = e.tag.removeprefix(CORE)
        check(
            set(e.attrib) <= attrs.get(tag, set()) | {"{" + PRODUCTION + "}UUID"},
            "unsupported model attribute",
        )
        tags = allowed.get(e.tag.removeprefix(CORE), set())
        check(all(c.tag in {CORE + t for t in tags} for c in e), "unsupported model element")
    unit = root.get("unit", "millimeter")
    check(unit in inv.UNITS, "unknown model unit")
    return unit, one(root, "resources"), children(one(root, "build"), "item")


def leaf(node, world, scale):
    verts = children(one(node, "vertices"), "vertex")
    tris = children(one(node, "triangles"), "triangle")
    check(verts and tris and len(tris) <= mesh.MAX_FACES, "empty or excessive mesh")
    v = np.array([[float(e.get(k, "nan")) for k in "xyz"] for e in verts])
    f = np.array([[inv.integer(e.get(k)) for k in ("v1", "v2", "v3")] for e in tris])
    check(f.max() < len(v) and np.isfinite(v).all() and np.abs(v).max() <= 1e6, "invalid mesh data")
    v = (v @ world[:3, :3] + world[3, :3]) * scale
    check(np.abs(v).max() <= 1e6, "excessive placed coordinates")
    if np.linalg.det(world[:3, :3]) < 0:
        f = f[:, [0, 2, 1]]
    mesh.inspect(v[f])
    return (
        "".join("v %.17g %.17g %.17g\n" % tuple(x) for x in v)
        + "".join("f %d %d %d\n" % tuple(x) for x in f + 1)
    ).encode("ascii")


def _instances(raw, license_name, rejected=None):
    files, trees = open_package(raw)
    evidence = signals(trees)
    license_id = LICENSES.get(license_name.casefold().strip())
    check(
        license_id
        and set(evidence["embedded_licenses"]) <= {license_id}
        and not evidence["attribution_requires_review"],
        "embedded or reviewed rights need reconciliation",
    )
    refs = relationships(files)
    start = refs[""][0]
    plain = CONFIG not in trees
    if plain:
        # No slicer semantics may be inferred from an unlabelled multipart file.
        with zipfile.ZipFile(BytesIO(raw)) as z:
            names = {e.filename.casefold() for e in z.infolist() if not e.is_dir()}
        check(names == {"[content_types].xml", "_rels/.rels", start}, "missing explicit part roles")
    else:
        check(
            not any(
                k.endswith((".3mf", ".config"))
                and k != CONFIG
                and not re.fullmatch(
                    r"metadata/(project_settings|filament_settings_[0-9]+|slice_info)\.config", k
                )
                for k in files
            ),
            "unsupported additional configuration",
        )
        roles = positive_roles(trees.pop(CONFIG))
    objects = {}
    units = set()
    items = []
    for name, root in trees.items():
        unit, resources, build = read_model(files[name][1], root)
        units.add(unit)
        check(name == start or not build, "multiple build roots")
        items.extend(build)
        for o in resources:
            key = (name, inv.integer(o.get("id")))
            check(
                key[1] > 0 and key not in objects and o.get("type", "model") == "model",
                "invalid object or role",
            )
            check(len(o) == 1, "ambiguous object representation")
            objects[key] = o[0]
    check(len(units) == 1 and items, "mixed units or empty build")
    if plain:
        check(
            len(items) == len(objects) == 1 and next(iter(objects.values())).tag == CORE + "mesh",
            "plain package must contain one direct model mesh",
        )
        oid = next(iter(objects))[1]
        roles = {oid: {oid}}
    unit = units.pop()
    seen = set()
    used = set()
    visits = faces = vertices = count = 0

    def visit(owner, e, parent, path, root_id, leaves):
        nonlocal visits, faces, vertices, count
        visits += 1
        check(visits <= MAX_VISITS and len(path) < 48, "component expansion limit")
        link = inv.link(e, owner)
        part, oid = link["part"], link["object"]
        key = (part, oid)
        check(part == owner or part in refs.get(owner, []), "undeclared model relationship")
        check(key in objects and key not in path, "unresolved or cyclic component")
        seen.add(key)
        world = matrix(e, link["transform"]) @ parent
        check(
            np.abs(world).max() <= 1e8 and abs(np.linalg.det(world[:3, :3])) > 1e-12,
            "invalid composed transform",
        )
        node = objects[key]
        chain = path + [key]
        if node.tag == CORE + "components":
            check(len(node) > 0, "empty components")
            for child in node:
                yield from visit(part, child, world, chain, root_id, leaves)
        else:
            check(
                oid in roles[root_id] and leaves.setdefault(oid, part) == part,
                "missing or ambiguous leaf role",
            )
            faces += len(one(node, "triangles"))
            vertices += len(one(node, "vertices"))
            count += 1
            check(
                count <= MAX_INSTANCES and faces <= 300000 and vertices <= 400000,
                "expanded geometry limit",
            )
            record = dict(
                role_basis="single_core_model" if plain else "explicit_normal_part",
                build_index=i,
                chain=chain,
                source_unit=unit,
                world_row_matrix=world.tolist(),
            )
            try:
                data = leaf(node, world, inv.UNITS[unit])
            except ValueError as exc:
                if rejected is None:
                    raise
                rejected.append(dict(**record, reason=str(exc)))
            else:
                yield record, data

    for i, item in enumerate(items):
        rid = inv.integer(item.get("objectid"))
        check(rid in roles and inv.link(item, start)["part"] == start, "unassigned build role")
        used.add(rid)
        leaves = {}
        yield from visit(start, item, np.eye(4), [], rid, leaves)
        check(leaves.keys() == roles[rid], "unmatched role declarations")
    check(used == roles.keys() and seen == objects.keys(), "unbuilt resources or roles")


def review_components(raw, license_name):
    """For a reviewed package, return separate passing leaves and geometry failures.

    Reject rights, role or structural failures across the entire package. Only
    release results after traversing every instance. Callers must record every
    failure and preserve the source rights, family, revision and split.
    """
    rejected = []
    return list(_instances(raw, license_name, rejected)), rejected


def build(manifest, output):
    manifest, output = Path(manifest), Path(output)
    rows = org.inventory(manifest)
    check(len(rows) == 1, "one source package per extraction")
    src = next(iter(rows.values()))
    check(
        not src["parent_asset_ids"] and src.get("caption") is None,
        "review ancestry separately and label each leaf independently",
    )
    check(src.get("units") == "mm", "output units must be mm")
    org.validate(src)
    raw = org.asset(manifest.parent, src, inv.LIMIT)
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose a fresh output")
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "package"
        stage.mkdir(mode=0o700)
        target = stage / "inventory.jsonl"
        count = 0
        with target.open("x") as writer:
            for count, (record, data) in enumerate(_instances(raw, src["rights"]["license"]), 1):
                key = org.ident(f"{src['asset_id']}-{count:03d}")
                name = key + ".obj"
                (stage / name).write_bytes(data)
                row = dict(
                    src,
                    asset_id=key,
                    component_id=key,
                    path=name,
                    sha256=org.digest(data),
                    unit_evidence="3MF model units converted to mm after build and component placement",
                    assembly17=dict(
                        package_sha256=src["sha256"], source_asset_id=src["asset_id"], **record
                    ),
                )
                writer.write(json.dumps(row, allow_nan=False) + "\n")
        summary = org.build(target, stage / "dataset")
        check(count and summary["accepted"] == count, "incomplete geometry validation")
        stage.rename(output)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit").add_argument("package", type=Path)
    p = sub.add_parser("build")
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                audit(args.package) if args.cmd == "audit" else build(args.manifest, args.output),
                indent=2,
            )
        )
    except (ValueError, OSError, ET.ParseError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
