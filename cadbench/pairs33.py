"""Prepare private three-view inputs and separate geometry supervision for one reviewed release."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import catalog26, generate33, grid28, organic16 as o
from .benchmark28 import digest
from .generate28 import read
from .organic16_mesh import check, targets


def records(root):
    rows = o.inventory(root / "inventory.jsonl")
    summary = read(root / "bounded/summary.json")
    check(summary["inventory_sha256"] == o.digest_lines(rows), "changed inventory")
    seen = set()
    for line in (root / "bounded/index.jsonl").read_text().splitlines():
        d = json.loads(line, object_pairs_hook=o.unique)
        key = d["asset_id"]
        check(
            key not in seen and rows[key] == d["provenance"] and d["split"] == rows[key]["split"],
            "inconsistent release",
        )
        seen.add(key)
        yield rows[key], d["mesh"]["normalized_sha256"]
    check(len(seen) == len(rows) == summary["accepted"] > 0, "incomplete release")


def identities(row, fp):
    return (
        catalog26.aliases(row)
        | {(k, row[k]) for k in ("creator_id", "project_id", "source", "sha256")}
        | {("geometry", fp)}
    )


def eligible(row, fp, protected):
    check(
        row["status"] == "reviewed"
        and row["split"] == "train"
        and row.get("intended_use") == "training"
        and row["rights"].get("local_training") == "allow",
        "expected reviewed local training release",
    )
    check(not identities(row, fp) & protected, "protected identity or geometry")


def run(root, protected, output):
    check(
        protected and not output.exists(), "supply protected evaluation releases and a fresh output"
    )
    blocked = set()
    for release in protected:
        for row, fp in records(release):
            blocked.update(identities(row, fp))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "pairs"
        stage.mkdir(mode=0o700)
        rows = []
        seen = set()
        for row, fp in records(root):
            eligible(row, fp, blocked)
            check(fp not in seen, "duplicate training geometry")
            seen.add(fp)
            _, tri = grid28.source(root, (row, fp))
            arrays = targets(tri)[1]
            extra = generate33.observe(tri, arrays)
            folder = stage / f"pair-{len(rows):05}"
            folder.mkdir()
            np.savez_compressed(folder / "input.npz", **arrays)
            np.savez_compressed(
                folder / "views.npz",
                depth=[d for d, _ in extra["views"]],
                mask=[m for _, m in extra["views"]],
            )
            if "sections" in extra:
                o.write(folder / "sections.json", extra["sections"])
            rows.append(
                dict(
                    folder=folder.name,
                    asset=row["asset_id"],
                    geometry=fp,
                    license=row["rights"]["license"],
                    missing_sections=extra.get("reason"),
                    files={p.name: digest(p) for p in folder.iterdir()},
                )
            )
        result = dict(
            schema="formacad.private.pairs33.v1",
            split="train",
            index=digest(root / "bounded/index.jsonl"),
            protected=[digest(p / "bounded/index.jsonl") for p in protected],
            rows=rows,
        )
        o.write(stage / "manifest.json", result)
        stage.rename(output)
    return dict(pairs=len(rows), sections=sum("sections.json" in r["files"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
