"""Replay static FreeCAD extraction across the finish dispatch correction.

Run on the exact release and trusted locally generated corpus outputs. The old
reader is reconstructed from the installed module and checked against the
measured source digest before import. This does not execute archived CAD code.
"""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import corpus, import_fc  # noqa: E402

OLD_HASH = "206e36e2415cb42b5671430835e21389007499b62ddaf637c79cb2591deaceec"
OLD_BRANCH = """                elif candidate(types) and (
                    "PartDesign::Body" not in types or types.intersection(FINISH)
                ):
                    graph = classic(root, archive)
"""


def previous(tmp):
    reader = Path(import_fc.__file__)
    text = reader.read_text()
    start = text.index("                elif candidate(types)")
    end = text.index('                elif "PartDesign::Pad" in types and needs_frames', start)
    source = (text[:start] + OLD_BRANCH + text[end:]).encode()
    if sha256(source).hexdigest() != OLD_HASH:
        raise ValueError("run against the exact dispatch correction release")
    path = tmp / "previous.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("cadbench.previous", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    files = sorted(p for p in reader.parent.glob("*.py") if p.name != "corpus.py")
    files.append(ROOT / "scripts/freecad-python")
    h = sha256()
    for p in files:
        h.update(
            p.name.encode() + b"\0" + sha256(source if p == reader else p.read_bytes()).digest()
        )
    return old, h.hexdigest()


def extract(reader, path):
    with TemporaryDirectory() as folder:
        saved = Path(folder) / "reference.brep"
        try:
            graph = reader.extract(path, saved)
        except ValueError as exc:
            return "rejected", type(exc).__name__, str(exc)
        return "translated", graph, sha256(saved.read_bytes()).hexdigest()


def inputs(args):
    for row in corpus.read_rows(ROOT / "results/sources/inventory.jsonl"):
        if row["source"] == "freecad":
            yield "development", args.freecad / row["path"], row["sha256"]
    for name, run in [("community", args.community), ("printer", args.printer)]:
        specs = corpus.read_rows(run / "manifest.jsonl")
        report = json.loads((run / "report.json").read_text())
        for i, (spec, row) in enumerate(zip(specs, report["records"], strict=True)):
            if row["source"] == "freecad":
                yield name, Path(spec["source"]), row["sha256"]
            if row.get("both_exports_verified") and row["grade"] in ("A", "B"):
                (digest,) = [e["sha256"] for e in row["exports"] if e["format"] == "freecad"]
                yield name + "_native", run / f"converted/{i:05d}/native/part.FCStd", digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("freecad", "community", "printer", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    groups = {}
    with TemporaryDirectory() as tmp:
        old, before = previous(Path(tmp))
        for group, path, digest in inputs(args):
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed input {path}")
            a = extract(old, path)
            b = extract(import_fc, path)
            if a != b:
                raise ValueError(f"dispatch changed extraction for {path}")
            groups.setdefault(group, Counter())[a[0]] += 1
    if [sum(groups[k].values()) for k in ("development", "community", "printer")] != [45, 255, 50]:
        raise ValueError("incomplete original inputs")
    report = dict(
        scope="Paired static extraction only. Compare the full graph and saved BREP SHA-256 on success, or exception type and message on rejection. Native groups include both-export-verified designs from either source format. No geometry rebuild is counted here.",
        before_implementation_sha256=before,
        after_implementation_sha256=corpus.code_digest(),
        before_reader_sha256=OLD_HASH,
        after_reader_sha256=sha256(Path(import_fc.__file__).read_bytes()).hexdigest(),
        identical=groups,
        changed=0,
    )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
