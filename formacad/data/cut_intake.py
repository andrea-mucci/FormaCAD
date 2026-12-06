"""Freeze or replay private, creator-separated Wikimedia Commons STL releases."""

import formacad.data.topology_intake as topology_intake_module
import argparse
from hashlib import sha1
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import formacad.data.solid_catalog as solid_catalog_module
import formacad.data.mesh_catalog as mesh_catalog_module
import formacad.data.source_intake as source_intake_module
import formacad.data.channel_intake as channel_intake_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check

LICENSES = {
    **source_intake_module.LICENSES,
    **{
        f"CC BY-SA {v}": (f"CC BY-SA {v}", f"https://creativecommons.org/licenses/by-sa/{v}/")
        for v in ("3.0", "4.0")
    },
}


def metadata(review, raw, role):
    r = json.loads(review, object_pairs_hook=sources_module.unique)
    check(r["approved"] is True and r["rights_checked"] is True, "unreviewed")
    check(role in channel_intake_module.ROLES and role == r["role"], "wrong role")
    page = r["page"]
    k, rev = page["pageid"], page["lastrevid"]
    check(
        page["ns"] == 6
        and all(type(n) is int and n > 0 for n in (k, rev))
        and len(page["imageinfo"]) == 1,
        "expected one Commons file revision",
    )
    image = page["imageinfo"][0]
    title = sources_module.text(page["title"])
    name = title.removeprefix("File:").replace(" ", "_")
    src = image["descriptionurl"]
    download = image["url"]
    check(
        title.startswith("File:")
        and name.lower().endswith(".stl")
        and src.startswith(source_intake_module.SITE + "wiki/File:")
        and unquote(urlsplit(src).path) == "/wiki/File:" + name
        and download.startswith("https://upload.wikimedia.org/wikipedia/commons/")
        and unquote(urlsplit(download).path.split("/")[-1]) == name,
        "inconsistent Commons URLs",
    )
    check(
        len(raw) == image["size"]
        and sha1(raw).hexdigest() == image["sha1"]
        and sources_module.digest(raw) == r["sha256"],
        "changed original",
    )
    ext = image["extmetadata"]

    def field(key):
        return source_intake_module.plain(ext.get(key, {}).get("value", ""))

    check(field("Credit").casefold() == "own work" and not field("Restrictions"), "ownership")
    label = field("LicenseShortName")
    url = (
        field("LicenseUrl").replace("http://", "https://").removesuffix("/deed.en").rstrip("/")
        + "/"
    )
    check(label in LICENSES and url == LICENSES[label][1], "unsupported or conflicting license")
    artist = field("Artist")
    aliases = r["aliases"]
    check(isinstance(aliases, list), "supply reviewed aliases")
    # Include Commons account names behind display names for historical comparisons.
    linked = re.findall(r"/wiki/User:([^#?\s\"'<>]+)", ext["Artist"]["value"])
    aliases = sorted(set(aliases + [unquote(s).replace("_", " ") for s in linked]))
    check(
        all(source_intake_module.credit(sources_module.text(s)) for s in [artist, *aliases]),
        "missing creator",
    )
    creator = "commons-" + sources_module.digest(source_intake_module.credit(artist).encode())[:24]
    key = f"commons-{k}"
    row = dict(
        schema=sources_module.SCHEMA,
        asset_id=key,
        project_id=f"commons-page-{k}",
        project_title=title,
        component_id=key,
        family_id=creator,
        creator_id=creator,
        creator_credit=artist,
        source=src,
        revision=str(rev),
        retrieved_utc=r["retrieved_utc"],
        parent_asset_ids=[],
        path=f"mesh/{key}.stl",
        sha256=sources_module.digest(raw),
        units="mm",
        unit_evidence="Unitless STL. Millimetres assumed.",
        scale_verified=False,
        split=channel_intake_module.ROLES[role],
        intended_use=role,
        status="reviewed",
        caption=None,
        changes="Oriented binary STL with near-zero coordinates snapped. "
        "Sources above the face budget undergo topology-checked simplification. "
        "Derived surface samples and depth images.",
        rights=dict(
            license=LICENSES[label][0],
            license_url=url,
            evidence_id=key,
            acquisition="allow",
            local_training="allow",
            local_evaluation="allow",
            commercial_use="unknown",
            redistribution="deny",
            weight_release="deny",
            share_alike=label.startswith("CC BY-SA"),
        ),
        evidence=dict(
            review_sha256=sources_module.digest(review),
            source_sha256=sources_module.digest(raw),
            aliases=aliases,
            attribution=field("Attribution"),
            download=download,
            revision_url=source_intake_module.SITE + f"w/index.php?oldid={rev}",
            source_timestamp=sources_module.text(image["timestamp"]),
        ),
    )
    if "conversion" in r:
        check(r["conversion"] == "bounded27", "unknown conversion")
        row["evidence"]["conversion"] = "bounded27"
    sources_module.validate(row)
    return row


def credits(row):
    evidence, rights = row["evidence"], row["rights"]
    return "\n".join(
        [
            row["project_title"],
            row["creator_credit"],
            evidence["attribution"],
            row["source"],
            evidence["revision_url"],
            rights["license"],
            rights["license_url"],
            row["changes"],
            "",
        ]
    )


def _build(root, role, protected, output, history):
    blocked, signatures = history
    rows, rejected, reviewed = [], {}, {}
    for folder in ("mesh", "reviews"):
        (output / folder).mkdir(parents=True)
    for path in sorted(root.glob("*.json")):
        key = path.stem
        review = sources_module.blob(root, path.name, 65536)
        raw = sources_module.blob(root, key + ".stl", sources_module.LIMIT)
        row = metadata(review, raw, role)
        check(key == row["asset_id"].removeprefix("commons-"), "wrong review filename")
        reviewed[key] = sources_module.digest(review)
        try:
            if row["evidence"].get("conversion") == "bounded27":
                derived, stats = mesh_catalog_module.convert(raw, ".stl")
                row["evidence"]["geometry"] = stats
                row["changes"] = (
                    "Oriented binary STL with near-zero coordinates snapped. "
                    f"Faces {stats['before']['faces']} to {stats['after']['faces']}. "
                    "Checked topology, extent, area and volume. Derived samples and depth images."
                )
            else:
                derived = solid_catalog_module.convert(raw, ".stl")
            row["sha256"] = sources_module.digest(derived)
            channel_intake_module.admit(
                blocked, signatures, channel_intake_module.describe(row, derived)
            )
        except ValueError as exc:
            rejected[key] = str(exc)
            continue
        rows.append(row)
        (output / row["path"]).write_bytes(derived)
        (output / "reviews" / path.name).write_bytes(review)
        (output / "reviews" / (key + ".stl")).write_bytes(raw)
    check(rows, "no eligible geometry")
    manifest = output / "inventory.jsonl"
    manifest.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (output / "CREDITS.txt").write_text("\n".join(map(credits, rows)))
    sources_module.write(
        output / "screening.json",
        dict(
            role=role,
            reviewed=reviewed,
            rejected=rejected,
            protected_indexes=[
                sources_module.digest((p / "index.jsonl").read_bytes()) for p in protected
            ],
        ),
    )
    sources_module.build(manifest, output / "bounded", creator_holdout=True)
    summary = json.loads((output / "bounded/summary.json").read_text())
    check(summary["accepted"] == len(rows), "incomplete release")
    return len(rows)


def files(root):
    check(root.is_dir() and not root.is_symlink(), "expected release directory")
    out = {}
    for path in root.rglob("*"):
        check(not path.is_symlink(), "unexpected link")
        if not path.is_dir():
            check(path.is_file(), "unexpected release entry")
            out[path.relative_to(root)] = sources_module.digest(path.read_bytes())
    return out


def run(root, role, protected, output, verify=False):
    """Replay all decisions including rejected candidates using the original review directory."""
    check(verify or not output.exists(), "choose fresh destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        n = _build(root, role, protected, stage, topology_intake_module.exclusions(protected))
        if verify:
            check(files(stage) == files(output), "release differs from replay")
        else:
            stage.rename(output)
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=channel_intake_module.ROLES, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "catalog26": "solid_catalog_module",
        "catalog27": "mesh_catalog_module",
        "intake22": "source_intake_module",
        "intake29": "channel_intake_module",
        "o": "sources_module",
    },
)
