"""Prepare private three-view inputs and separate geometry supervision for one reviewed release."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import formacad.data.solid_catalog as solid_catalog_module
import formacad.cli.cut_generation as cut_generation_module
import formacad.kernel.grid as grid_module
import formacad.data.sources as sources_module
from formacad.eval.occupancy_benchmark import digest
from formacad.cli.occupancy_generation import read
from formacad.data.mesh_io import check, targets


def records(root):
    rows = sources_module.inventory(root / "inventory.jsonl")
    summary = read(root / "bounded/summary.json")
    check(summary["inventory_sha256"] == sources_module.digest_lines(rows), "changed inventory")
    seen = set()
    for line in (root / "bounded/index.jsonl").read_text().splitlines():
        d = json.loads(line, object_pairs_hook=sources_module.unique)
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
        solid_catalog_module.aliases(row)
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
            _, tri = grid_module.source(root, (row, fp))
            arrays = targets(tri)[1]
            extra = cut_generation_module.observe(tri, arrays)
            folder = stage / f"pair-{len(rows):05}"
            folder.mkdir()
            np.savez_compressed(folder / "input.npz", **arrays)
            np.savez_compressed(
                folder / "views.npz",
                depth=[d for d, _ in extra["views"]],
                mask=[m for _, m in extra["views"]],
            )
            if "sections" in extra:
                sources_module.write(folder / "sections.json", extra["sections"])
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
        sources_module.write(stage / "manifest.json", result)
        stage.rename(output)
    return dict(pairs=len(rows), sections=sum("sections.json" in r["files"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "catalog26": "solid_catalog_module",
        "generate33": "cut_generation_module",
        "grid28": "grid_module",
        "o": "sources_module",
    },
)
