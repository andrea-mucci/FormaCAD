"""Offline structural inventory of a 3MF or a ZIP containing 3MF files."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

MB = 1024 * 1024
LIMIT = 32 * MB
TOTAL = 96 * MB
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
UNITS = {
    "micron": 0.001,
    "millimeter": 1,
    "centimeter": 10,
    "inch": 25.4,
    "foot": 304.8,
    "meter": 1000,
}
ROLES = {
    "ModelPart": "part",
    "NegativeVolume": "negative",
    "ParameterModifier": "modifier",
    "SupportEnforcer": "support_enforcer",
    "SupportBlocker": "support_blocker",
    "SeamPosition": "seam",
}
IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def archive(raw, budget):
    # Cap central directory size before ZipFile allocates entries. Restrict
    # this reader to single-disk archives and the fixed-size ZIP64 trailer.
    i = raw.rfind(b"PK\x05\x06", max(0, len(raw) - 65557))
    check(i >= 0 and i + 22 <= len(raw), "Missing ZIP directory.")
    disk, start, n, count, size, offset, comment = struct.unpack_from("<4H2IH", raw, i + 4)
    end = i
    if i >= 20 and raw[i - 20 : i - 16] == b"PK\x06\x07":
        volume, end, disks = struct.unpack_from("<IQI", raw, i - 16)
        check(
            not volume and disks == 1 and end + 76 == i and raw[end : end + 4] == b"PK\x06\x06",
            "Unsupported ZIP64 locator.",
        )
        length, _, _, disk, start, n, count, size, offset = struct.unpack_from(
            "<QHHIIQQQQ", raw, end + 4
        )
        check(length == 44, "Unsupported ZIP64 extension.")
    check(
        not disk
        and not start
        and n == count
        and 0 < count <= 256
        and size <= 256 * 1024
        and offset + size == end
        and i + 22 + comment == len(raw),
        "Unsupported or excessive ZIP directory.",
    )
    kept = {}
    seen = set()
    with zipfile.ZipFile(BytesIO(raw)) as z:
        check(len(z.infolist()) == count, "Inconsistent ZIP directory.")
        for e in z.infolist():
            name = unicodedata.normalize("NFKC", e.orig_filename)
            parts = name.removesuffix("/").split("/")
            check(
                len(name) <= 512
                and len(parts) <= 16
                and not re.search(r"[\\:%\x00-\x1f]", name)
                and all(p and p == p.rstrip(". ") for p in parts),
                "Unsafe member name.",
            )
            key = name.removesuffix("/").casefold()
            check(key not in seen, "Duplicate member name.")
            seen.add(key)
            kind = stat.S_IFMT(e.external_attr >> 16)
            check(
                kind in (0, stat.S_IFDIR if e.is_dir() else stat.S_IFREG)
                and not (e.flag_bits & 1)
                and e.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                "Unsupported member type or compression.",
            )
            budget[0] -= e.file_size
            check(
                budget[0] >= 0
                and 0 <= e.file_size <= LIMIT
                and e.file_size <= max(4096, e.compress_size * 200),
                "Archive exceeds expansion limits.",
            )
            if not e.is_dir() and key.endswith((".3mf", ".model", ".config", ".rels")):
                with z.open(e) as stream:
                    data = stream.read(LIMIT + 1)
                check(len(data) == e.file_size, "Invalid member length.")
                kept[key] = (name, data)
    return kept


class LimitedTree(ET.TreeBuilder):
    def __init__(self):
        super().__init__()
        self.depth = self.count = 0

    def start(self, tag, attrs):
        self.depth += 1
        self.count += 1
        check(
            self.depth <= 40
            and self.count <= 300000
            and len(tag) <= 256
            and len(attrs) <= 64
            and all(len(k) <= 256 and len(v) <= 8192 for k, v in attrs.items()),
            "XML limit exceeded.",
        )
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)

    def doctype(self, *args):
        raise ValueError("Document types are disabled.")

    def pi(self, *args):
        raise ValueError("Processing instructions are disabled.")


def xml(raw):
    text = raw.decode("utf-8-sig")
    check("\x00" not in text and "<!DOCTYPE" not in text and "<!ENTITY" not in text, "Unsafe XML.")
    return ET.fromstring(text, parser=ET.XMLParser(target=LimitedTree()))


def integer(s):
    check(isinstance(s, str) and re.fullmatch("[0-9]{1,10}", s), "Invalid index.")
    return int(s)


def target_part(owner, raw):
    """Resolve only package-local paths. Never turn a URI into a filesystem path."""
    path = unicodedata.normalize("NFKC", raw).casefold()
    parts = path.removeprefix("/").split("/")
    check(
        len(path) <= 512
        and len(parts) <= 16
        and path.endswith(".model")
        and not re.search(r"[\\:%?#\x00-\x1f]", path)
        and all(p and p == p.rstrip(". ") for p in parts),
        "Unsafe component part reference.",
    )
    if path.startswith("/"):
        return "/".join(parts)
    return owner.rpartition("/")[0] + ("/" if "/" in owner else "") + path


def link(e, owner):
    transform = (
        [float(x) for x in e.get("transform", "").split()]
        if "transform" in e.attrib
        else IDENTITY.copy()
    )
    check(len(transform) == 12 and all(math.isfinite(x) for x in transform), "Invalid transform.")
    paths = [v for k, v in e.attrib.items() if k == "path" or k.endswith("}path")]
    check(len(paths) <= 1, "Ambiguous component part reference.")
    return dict(
        part=target_part(owner, paths[0]) if paths else owner,
        object=integer(e.get("objectid")),
        transform=transform,
        printable=e.get("printable"),
    )


def model(raw, flags, owner):
    root = xml(raw)
    check(root.tag == CORE + "model", "Unsupported core model namespace.")
    unit = root.get("unit", "millimeter")
    check(unit in UNITS, "Unknown unit.")
    if root.get("requiredextensions"):
        flags.add("required_extensions_not_interpreted")
    objects = {}
    for node in root.findall(f"{CORE}resources/{CORE}object"):
        oid = integer(node.get("id"))
        check(
            oid > 0 and oid not in objects and len(objects) < 4096,
            "Invalid or excessive object IDs.",
        )
        meshes = node.findall(CORE + "mesh")
        components = [link(e, owner) for e in node.findall(f"{CORE}components/{CORE}component")]
        check(len(components) <= 8192 and len(meshes) <= 1, "Excessive components or meshes.")
        if bool(meshes) == bool(components):
            flags.add("unresolved_object_representation")
        item = objects[oid] = dict(
            id=oid,
            type=node.get("type", "model"),
            mesh=bool(meshes),
            vertices=0,
            triangles=0,
            components=components,
        )
        if meshes:
            verts = meshes[0].findall(f"{CORE}vertices/{CORE}vertex")
            tris = meshes[0].findall(f"{CORE}triangles/{CORE}triangle")
            check(verts and tris, "Empty mesh.")
            for v in verts:
                check(all(math.isfinite(float(v.get(k, "nan"))) for k in "xyz"), "Invalid vertex.")
            for t in tris:
                indices = {integer(t.get(k)) for k in ("v1", "v2", "v3")}
                check(len(indices) == 3 and max(indices) < len(verts), "Invalid triangle indices.")
            item.update(vertices=len(verts), triangles=len(tris))
    build = [link(e, owner) for e in root.findall(f"{CORE}build/{CORE}item")]
    check(objects, "Missing resources.")
    return dict(
        unit=unit,
        unit_defaulted="unit" not in root.attrib,
        mm_per_unit=UNITS[unit],
        meshes=sum(v["mesh"] for v in objects.values()),
        objects=list(objects.values()),
        build=build,
    )


def check_assembly(records, flags):
    """IDs are local to each model part. Resource-only parts may have empty builds."""
    objects = {(r["part"], o["id"]): o for r in records for o in r["objects"]}
    roots = [item for r in records for item in r["build"]]
    check(roots, "No package build items.")
    units = {r["part"]: r["unit"] for r in records}
    depths = {}

    def visit(edge, path):
        key = (edge["part"], edge["object"])
        check(key not in path and len(path) < 64, "Cyclic or deep component graph.")
        edge["resolved"] = key in objects
        if key not in objects:
            flags.add("unresolved_object_reference")
            return 0
        if key not in depths:
            obj = objects[key]
            depth = 1
            for child in obj["components"]:
                if child["part"] in units and units[child["part"]] != units[key[0]]:
                    flags.add("mixed_component_units")
                depth = max(depth, 1 + visit(child, path | {key}))
            depths[key] = depth
        check(len(path) + depths[key] <= 64, "Deep component graph.")
        return depths[key]

    for entry in roots:
        visit(entry, set())
    if depths.keys() != objects.keys():
        flags.add("unbuilt_resources")
    for part, oid in objects:
        visit(dict(part=part, object=oid), set())


def volumes(raw, objects, flags):
    config = xml(raw)
    check(config.tag == "config", "Unsupported volume metadata.")
    counts = {v: 0 for v in [*ROLES.values(), "unknown"]}
    entries = []
    sizes = {o["id"]: o["triangles"] for o in objects if o["mesh"]}
    ranges = {}
    for obj in config.findall("object"):
        oid = integer(obj.get("id"))
        for v in obj.findall("volume"):
            start, end = integer(v.get("firstid")), integer(v.get("lastid"))
            check(start <= end, "Inverted volume range.")
            metadata = {}
            for e in v.findall("metadata"):
                key = e.get("key")
                if key in ("volume_type", "modifier"):
                    check(key not in metadata, "Duplicate volume role.")
                    metadata[key] = e.get("value")
            role = ROLES.get(metadata.get("volume_type"), "unknown")
            if "volume_type" not in metadata and metadata.get("modifier") == "1":
                role = "modifier"
            if role != "part":
                flags.add("slicer_semantics_require_review")
            if role == "unknown":
                flags.add("unknown_volume_role")
            counts[role] += 1
            ranges.setdefault(oid, []).append((start, end))
            entries.append(dict(object=oid, first_triangle=start, last_triangle=end, role=role))
    for oid in sizes.keys() | ranges.keys():
        cursor = 0
        for start, end in sorted(ranges.get(oid, [])):
            if start != cursor:
                flags.add("unresolved_volume_ranges")
            cursor = end + 1
        if cursor != sizes.get(oid):
            flags.add("unresolved_volume_ranges")
    return dict(counts=counts, volumes=entries)


def package(raw, budget):
    members = archive(raw, budget)
    flags = {"geometry_and_printability_unverified", "transforms_recorded_not_applied"}
    models = [(k, data) for k, (_, data) in members.items() if k.endswith(".model")]
    check(0 < len(models) <= 16, "Missing or excessive model parts.")
    if len(models) > 1:
        flags.add("multiple_model_parts_not_assembled")
    records = [dict(part=k, **model(data, flags, k)) for k, data in models]
    check_assembly(records, flags)
    configs = [k for k in members if k.endswith("model.config")]
    supported = ["metadata/slic3r_pe_model.config", "metadata/prusaslicer_model.config"]
    roles = None
    if len(configs) == 1 and configs[0] in supported and len(records) == 1:
        roles = volumes(members[configs[0]][1], records[0]["objects"], flags)
    elif configs:
        flags.add("unresolved_volume_metadata")
    else:
        flags.add("volume_roles_not_declared")
    for key, (_, data) in members.items():
        if key.endswith(".rels"):
            rels = xml(data)
            if any(e.get("TargetMode", "").lower() == "external" for e in rels):
                flags.add("external_relationship_ignored")
    return dict(
        sha256=sha256(raw).hexdigest(),
        models=records,
        slicer=roles,
        flags=sorted(flags),
        training_approved=False,
    )


def inspect(path):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        check(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= LIMIT, "Invalid archive file.")
        raw = stream.read(LIMIT + 1)
        check(len(raw) == st.st_size, "Archive changed while reading.")
    budget = [TOTAL]
    if path.suffix.lower() == ".3mf":
        packages = [dict(name=path.name, **package(raw, budget))]
    else:
        members = archive(raw, budget)
        inputs = [entry for key, entry in members.items() if key.endswith(".3mf")]
        check(0 < len(inputs) <= 16, "Expected one to sixteen 3MF files.")
        packages = [dict(name=name, **package(data, budget)) for name, data in inputs]
    return dict(schema="formacad.inventory16.v1", training_approved=False, packages=packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = inspect(args.archive)
        args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(args.output, "x", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, OSError, ET.ParseError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
