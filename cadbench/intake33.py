"""Freeze or replay private, creator-separated Wikimedia Commons STL releases."""

import argparse
from hashlib import sha1
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from . import catalog26, catalog27, intake22, intake29, organic16 as o
from .organic16_mesh import check

LICENSES = {
    **intake22.LICENSES,
    **{
        f"CC BY-SA {v}": (f"CC BY-SA {v}", f"https://creativecommons.org/licenses/by-sa/{v}/")
        for v in ("3.0", "4.0")
    },
}


def metadata(review, raw, role):
    r = json.loads(review, object_pairs_hook=o.unique)
    check(r["approved"] is True and r["rights_checked"] is True, "unreviewed")
    check(role in intake29.ROLES and role == r["role"], "wrong role")
    page = r["page"]
    k, rev = page["pageid"], page["lastrevid"]
    check(
        page["ns"] == 6
        and all(type(n) is int and n > 0 for n in (k, rev))
        and len(page["imageinfo"]) == 1,
        "expected one Commons file revision",
    )
    image = page["imageinfo"][0]
    title = o.text(page["title"])
    name = title.removeprefix("File:").replace(" ", "_")
    src = image["descriptionurl"]
    download = image["url"]
    check(
        title.startswith("File:")
        and name.lower().endswith(".stl")
        and src.startswith(intake22.SITE + "wiki/File:")
        and unquote(urlsplit(src).path) == "/wiki/File:" + name
        and download.startswith("https://upload.wikimedia.org/wikipedia/commons/")
        and unquote(urlsplit(download).path.split("/")[-1]) == name,
        "inconsistent Commons URLs",
    )
    check(
        len(raw) == image["size"]
        and sha1(raw).hexdigest() == image["sha1"]
        and o.digest(raw) == r["sha256"],
        "changed original",
    )
    ext = image["extmetadata"]

    def field(key):
        return intake22.plain(ext.get(key, {}).get("value", ""))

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
    check(all(intake22.credit(o.text(s)) for s in [artist, *aliases]), "missing creator")
    creator = "commons-" + o.digest(intake22.credit(artist).encode())[:24]
    key = f"commons-{k}"
    row = dict(
        schema=o.SCHEMA,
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
        sha256=o.digest(raw),
        units="mm",
        unit_evidence="Unitless STL. Millimetres assumed.",
        scale_verified=False,
        split=intake29.ROLES[role],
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
            review_sha256=o.digest(review),
            source_sha256=o.digest(raw),
            aliases=aliases,
            attribution=field("Attribution"),
            download=download,
            revision_url=intake22.SITE + f"w/index.php?oldid={rev}",
            source_timestamp=o.text(image["timestamp"]),
        ),
    )
    if "conversion" in r:
        check(r["conversion"] == "bounded27", "unknown conversion")
        row["evidence"]["conversion"] = "bounded27"
    o.validate(row)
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
        review = o.blob(root, path.name, 65536)
        raw = o.blob(root, key + ".stl", o.LIMIT)
        row = metadata(review, raw, role)
        check(key == row["asset_id"].removeprefix("commons-"), "wrong review filename")
        reviewed[key] = o.digest(review)
        try:
            if row["evidence"].get("conversion") == "bounded27":
                derived, stats = catalog27.convert(raw, ".stl")
                row["evidence"]["geometry"] = stats
                row["changes"] = (
                    "Oriented binary STL with near-zero coordinates snapped. "
                    f"Faces {stats['before']['faces']} to {stats['after']['faces']}. "
                    "Checked topology, extent, area and volume. Derived samples and depth images."
                )
            else:
                derived = catalog26.convert(raw, ".stl")
            row["sha256"] = o.digest(derived)
            intake29.admit(blocked, signatures, intake29.describe(row, derived))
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
    o.write(
        output / "screening.json",
        dict(
            role=role,
            reviewed=reviewed,
            rejected=rejected,
            protected_indexes=[o.digest((p / "index.jsonl").read_bytes()) for p in protected],
        ),
    )
    o.build(manifest, output / "bounded", creator_holdout=True)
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
            out[path.relative_to(root)] = o.digest(path.read_bytes())
    return out


def run(root, role, protected, output, verify=False):
    """Replay all decisions including rejected candidates using the original review directory."""
    check(verify or not output.exists(), "choose fresh destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        n = _build(root, role, protected, stage, intake29.intake24.exclusions(protected))
        if verify:
            check(files(stage) == files(output), "release differs from replay")
        else:
            stage.rename(output)
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=intake29.ROLES, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
