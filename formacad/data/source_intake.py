"""Screen reviewed Wikimedia Commons geometry and prepare private training observations."""

import formacad.models.profile_learning as profile_learning_module
import argparse
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

import numpy as np

import formacad.data.sources as sources_module
import formacad.solvers.transfer as transfer_module
import formacad.data.loft_examples as loft_examples_module
from formacad.kernel.profile_geometry import describe
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.commons22.v1"
LICENSES = {
    "CC0": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "CC BY 4.0": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
}
SITE = "https://commons.wikimedia.org/"


def plain(value):
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", value)).split())


def permission(row, page):
    sources_module.validate(row)
    key = row["asset_id"]
    e = row["evidence"]
    rights = row["rights"]
    check(
        row.get("intended_use") == "training"
        and row["split"] == "train"
        and not row["parent_asset_ids"]
        and row.get("caption") is None,
        "review standalone training geometry",
    )
    check(rights["redistribution"] == rights["weight_release"] == "deny", "private use required")
    check(
        type(page["pageid"]) is int
        and page["pageid"] > 0
        and key == f"commons-{page['pageid']}"
        and row["project_id"] == f"commons-page-{page['pageid']}",
        "wrong page",
    )
    check(
        str(page["lastrevid"]) == row["revision"]
        and e["revision_url"] == SITE + "w/index.php?oldid=" + row["revision"],
        "revision mismatch",
    )
    image = page["imageinfo"][0]

    def field(name):
        return plain(image["extmetadata"].get(name, {}).get("value", ""))

    label = field("LicenseShortName")
    check(not field("Restrictions") and label in LICENSES, "unsupported or restricted license")
    url = (
        field("LicenseUrl").replace("http://", "https://").removesuffix("/deed.en").rstrip("/")
        + "/"
    )
    check(
        (rights["license"], rights["license_url"]) == LICENSES[label]
        and url == rights["license_url"],
        "license mismatch",
    )
    check(
        row["creator_credit"] == e["creator"] == field("Artist")
        and e["credit"] == field("Credit")
        and e["attribution"] == field("Attribution"),
        "credit mismatch",
    )
    check(
        row["source"] == e["source"] == image["descriptionurl"]
        and row["source"].startswith(SITE + "wiki/File:"),
        "source mismatch",
    )
    check(
        e["download"] == image["url"]
        and image["url"].startswith("https://upload.wikimedia.org/wikipedia/commons/"),
        "download mismatch",
    )
    check(
        image["sha1"] == e["source_sha1"] and image["timestamp"] == e["source_timestamp"],
        "image revision mismatch",
    )
    check(
        row["path"] == "mesh/" + key + ".stl" and row["units"] == "mm" and bool(row.get("changes")),
        "expected documented millimetre STL",
    )
    return image


def checked_bytes(root, row, page):
    image = permission(row, page)
    mesh = sources_module.asset(root, row, sources_module.LIMIT)
    digest = row["evidence"]["source_sha256"]
    original = (
        mesh
        if digest == row["sha256"]
        else sources_module.blob(root, "original/" + row["asset_id"] + ".stl", 40 * 1024**2)
    )
    check(
        sources_module.digest(original) == digest
        and len(original) == image["size"]
        and hashlib.sha1(original).hexdigest() == image["sha1"],
        "original revision bytes changed",
    )
    return mesh, original


def credit(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if c.isalnum())


def near_mask(x, y):
    """Return all matching historical positions for audit and split screening."""
    if not len(y):
        return np.zeros(0, dtype=bool)
    y = np.asarray(y)
    d = np.abs(y - x)
    return (
        (np.max(d[:, :3] / np.maximum(0.03, (x[:3] + y[:, :3]) / 2), axis=1) < 0.08)
        & (d[:, 3:17].mean(axis=1) < 0.035)
        & (d[:, 17:38].mean(axis=1) < 0.035)
    )


def near(x, y):
    return bool(near_mask(x, y).any())


def tags(row, fingerprint):
    e = row.get("evidence", {})
    original = e.get("source_sha256", row["sha256"]) if isinstance(e, dict) else row["sha256"]
    return {
        ("bytes", row["sha256"]),
        ("bytes", original),
        ("normalized", fingerprint),
        ("source", row["source"]),
        ("project", row["project_id"]),
        ("id", row["asset_id"]),
    }


def identities(row):
    return {
        ("family", row["family_id"]),
        ("creator", row["creator_id"]),
        ("credit", credit(row["creator_credit"])),
    }


def prepare(root, protected, output, reserved=None, *, workers=1):
    check(protected and not output.exists(), "supply protected indexes and a fresh destination")
    blocked = set()
    signatures = []
    n = 0
    for item, raw in transfer_module.records(protected):
        row = item["provenance"]
        blocked.update(tags(row, item["mesh"]["normalized_sha256"]) | identities(row))
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            signatures.append(describe(z["points_mm"]))
        n += 1
    check(n, "empty protection set")
    sources = {}
    previous = set()
    for src in ([reserved] if reserved else []) + [root]:
        records = sources_module.inventory(src / "inventory.jsonl")
        pages = json.loads(
            sources_module.blob(src, "historical-evidence.json", sources_module.LIMIT),
            object_pairs_hook=sources_module.unique,
        )
        check(
            records.keys() == pages.keys() and not sources.keys() & records.keys(),
            "duplicate or missing source records",
        )
        for k in sorted(records):
            sources[k] = (src, records[k], pages[k])
        if src == reserved:
            previous.update(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        base = Path(temp) / "batch"
        release = base / "release"
        bounded = release / "bounded"
        train = base / "train"
        for path in (bounded / "train", release / "mesh", release / "original", train):
            path.mkdir(parents=True)
        rows = {}
        pages = {}
        items = []
        excluded = {}
        credits = []
        for k, (src, row, page) in sources.items():
            raw, original = checked_bytes(src, row, page)
            path = bounded / "train" / (k + ".npz")
            meta = sources_module.preprocess(raw, ".stl", 1, 2048, path, sources_module.MAX_FACES)
            with np.load(path, allow_pickle=False) as z:
                x = describe(z["points_mm"])
            own = tags(row, meta["normalized_sha256"])
            reasons = sorted(t for t, _ in (own | identities(row)) & blocked)
            if near(x, signatures):
                reasons.append("similar surface")
            if reasons:
                excluded[k] = reasons
                if k in previous:
                    # Excluded historical rows still block reuse of their geometry.
                    blocked.update(own)
                    signatures.append(x)
                path.unlink()
                continue
            # Training-only siblings may share an author or family. Never split this batch for evaluation.
            blocked.update(own)
            signatures.append(x)
            (release / row["path"]).write_bytes(raw)
            if original != raw:
                (release / "original" / (k + ".stl")).write_bytes(original)
            rows[k] = row
            pages[k] = page
            items.append(
                dict(
                    asset_id=k,
                    split="train",
                    file="train/" + path.name,
                    sha256=sources_module.digest(path.read_bytes()),
                    mesh=meta,
                    caption=None,
                    provenance=row,
                )
            )
            credits.extend(
                [
                    k,
                    row["project_title"],
                    row["creator_credit"],
                    row["evidence"]["credit"],
                    row["evidence"]["attribution"],
                    row["source"],
                    row["evidence"]["revision_url"],
                    row["rights"]["license"],
                    row["rights"]["license_url"],
                    row["changes"],
                    "",
                ]
            )
        check(rows, "no eligible geometry")
        (release / "CREDITS.txt").write_text("\n".join(credits))
        for path, values in [
            (release / "inventory.jsonl", rows.values()),
            (bounded / "index.jsonl", items),
        ]:
            path.write_text(
                "".join(json.dumps(v, sort_keys=True, allow_nan=False) + "\n" for v in values)
            )
        sources_module.write(release / "historical-evidence.json", pages)
        sources_module.write(release / "SOURCES.json", {k: r["evidence"] for k, r in rows.items()})
        sources_module.write(bounded / "quarantine.json", {})
        sources_module.write(
            bounded / "summary.json",
            dict(
                schema=sources_module.SCHEMA,
                inventory_sha256=sources_module.digest_lines(rows),
                assets=len(rows),
                accepted=len(rows),
                quarantined=0,
                splits={s: len(rows) if s == "train" else 0 for s in sources_module.SPLITS},
                creator_holdout=False,
                points=2048,
                binary_stl_limit=sources_module.MAX_FACES,
                seed=16,
                numpy=np.__version__,
                scope="Private training only",
            ),
        )
        ids = list(rows)
        with loft_examples_module.executor(workers) as pool:
            mapper = pool.map if pool else map
            arrays = loft_examples_module.collect(
                ids, dict.fromkeys(ids, release), rows, True, mapper
            )
        path = train / "train.npz"
        np.savez_compressed(path, **arrays)
        manifest = dict(
            schema=SCHEMA,
            ids=ids,
            reserved=sorted(previous & rows.keys()),
            new=sorted(rows.keys() - previous),
            excluded=excluded,
            protected_count=n,
            protected_indexes=[
                sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected
            ],
            training_sha256=sources_module.digest(path.read_bytes()),
            provenance=rows,
            archive=pages,
        )
        sources_module.write(train / "manifest.json", manifest)
        load(train)
        base.rename(output)
    return len(rows)


def load(folder):
    m = loft_examples_module.read(folder / "manifest.json")
    ids = m["ids"]
    check(
        m["schema"] == SCHEMA
        and len(ids) == len(set(ids)) > 0
        and set(ids) == m["provenance"].keys() == m["archive"].keys(),
        "invalid training manifest",
    )
    for k in ids:
        row = m["provenance"][k]
        check(row["asset_id"] == k, "wrong asset")
        permission(row, m["archive"][k])
    raw = sources_module.blob(folder, "train.npz", sources_module.LIMIT)
    check(sources_module.digest(raw) == m["training_sha256"], "training bytes changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        x, y = z["stats"], z["labels"]
    check(
        x.shape == (len(ids), profile_learning_module.POSES, 2, 52)
        and y.shape == (len(ids), 52)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid observations",
    )
    return x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reserved", type=Path)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print("Accepted", prepare(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"o": "sources_module", "transfer18": "transfer_module", "data": "loft_examples_module"},
)
