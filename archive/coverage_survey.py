"""Measure static translation coverage on the exact Phase 0 source inventory."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import import_cq, import_fc
from .design import resolve


def survey(inventory, roots):
    manifest = inventory.read_bytes()
    records = []
    seen = set()
    for line in manifest.splitlines():
        item = json.loads(line)
        kind, name = item["source"], item["path"]
        root = roots[kind].resolve(strict=True)
        original = (root / name).resolve(strict=True)
        if not original.is_relative_to(root) or Path(name).is_absolute() or (kind, name) in seen:
            raise ValueError(f"invalid or duplicate source path: {name}")
        seen.add((kind, name))
        with original.open("rb") as f:
            content = f.read(128 * 1024**2 + 1)
        digest = hashlib.sha256(content).hexdigest()
        if (
            len(content) > 128 * 1024**2
            or digest != item["sha256"]
            or len(content) != item["bytes"]
        ):
            raise ValueError(f"inventory size or SHA-256 mismatch: {name}")
        record = dict(source=kind, path=name, sha256=digest, training_approved=False)
        with TemporaryDirectory() as temp:
            # Parse the exact verified bytes, even if the source changes during the run.
            snapshot = Path(temp) / ("input.FCStd" if kind == "freecad" else "input.py")
            snapshot.write_bytes(content)
            stage = "extract"
            try:
                graph = (
                    import_fc.extract(snapshot, Path(temp) / "stored.brep")
                    if kind == "freecad"
                    else import_cq.extract(snapshot)
                )
                stage = "resolve"
                resolve(graph)
            except ValueError as exc:
                reason = " ".join(str(exc).split())
                record.update(status="rejected", stage=stage, reason=reason[:200])
            else:
                if "history_scope" in graph["metadata"]:
                    record["history_scope"] = graph["metadata"]["history_scope"]
                if "solver_fallback" in graph["metadata"]:
                    record["solver_fallback"] = graph["metadata"]["solver_fallback"]
                record.update(
                    status="translated",
                    features=len(graph["nodes"]),
                    parameters=len(graph["parameters"]),
                )
        records.append(record)
    if not records:
        raise ValueError("empty inventory")
    summary = {}
    for kind in sorted(roots):
        group = [r for r in records if r["source"] == kind]
        counts = Counter(r["status"] for r in group)
        summary[kind] = dict(
            files=len(group), translated=counts["translated"], rejected=counts["rejected"]
        )
    return dict(
        scope="Static extraction and arithmetic graph resolution only. No source execution, "
        "geometry comparison, edit verification or training approval.",
        inventory_sha256=hashlib.sha256(manifest).hexdigest(),
        verified_input_hashes=len(records),
        summary=summary,
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=Path("results/sources/inventory.jsonl"))
    p.add_argument("--freecad", type=Path, required=True)
    p.add_argument("--cadquery", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = survey(args.inventory, dict(freecad=args.freecad, cadquery=args.cadquery))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
