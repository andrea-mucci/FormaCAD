"""Package a verified synthetic pilot, keeping related variants together."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def package(root, out):
    summary = json.loads((root / "summary.json").read_text())
    pairs = root / "pairs.jsonl"
    if digest(pairs) != summary["sha256"]:
        raise ValueError("pair digest mismatch")
    records = json.loads((root / "roundtrip.json").read_text())["records"]
    verified = {
        (r["source"], r["format"]): r["sha256"] for r in records if r["ok"] and r["passed"] == 3
    }
    lines = pairs.read_text().splitlines()
    if len(lines) != summary["pairs"] or len(lines) != 3 * summary["designs"]:
        raise ValueError("incomplete pilot")
    out.mkdir(parents=True, exist_ok=False)
    splits = defaultdict(list)
    for i in range(summary["designs"]):
        src = root / "converted" / f"{i:05d}"
        group = lines[i * 3 : i * 3 + 3]
        family = json.loads(group[0])["family"]
        dest = out / "examples" / f"{family}-{i:03d}"
        dest.mkdir(parents=True)
        source = f"{i}.py"
        for j, line in enumerate(group):
            row = json.loads(line)
            if (
                row["id"] != f"{family}-{i}-{j}"
                or row["split"] != summary["split_by_family"][family]
                or row["training_approved"] is not False
            ):
                raise ValueError("inconsistent grouping or permission")
            splits[row["split"]].append(line)
            (dest / ("source.py" if not j else f"edit-{j - 1}.py")).write_text(row["completion"])
        for fmt, path in [("cadquery", src / "part.py"), ("freecad", src / "native/part.FCStd")]:
            if digest(path) != verified[source, fmt]:
                raise ValueError("changed reimported file")
            shutil.copyfile(path, dest / path.name)
        for name in ("part.step", "edit-0.step", "edit-1.step", "native.json"):
            shutil.copyfile(src / "native" / name, dest / name)
    for split, group in splits.items():
        (out / f"{split}.jsonl").write_text("\n".join(group) + "\n")
    for name in ("pairs.jsonl", "summary.json", "roundtrip.json"):
        shutil.copyfile(root / name, out / name)
    (out / "README.md").write_text("""# Synthetic CAD pilot

Open [the first frame](examples/frame-000/part.FCStd) in FreeCAD, select Dimensions, change a parameter and recompute. The native.json file maps controls and records the two edits. Dimensions use millimeters.

Each example includes the original CadQuery program in source.py, a reconstructed program in part.py, and the nominal STEP solid. Each edit starts from the nominal design. The two edit programs and matching STEP files use indices 0 and 1.

The last number in a pair ID is 0 for the original, 1 for edit-0 and 2 for edit-1. The middle number identifies the example directory. Each JSON line contains a prompt and a complete target program. The three split files partition pairs.jsonl by whole family. Use these for pipeline experiments. They remain pending review for training.

The targets passed geometric comparisons against separate OCCT constructions and analytical volume checks. Both reconstructed formats passed reimport checks. Shared kernels and five repeated templates limit the independence and diversity of this evidence. No physical prints were tested.
""")
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{digest(p)}  {p.relative_to(out)}\n" for p in sorted(out.rglob("*")) if p.is_file()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    package(a.run, a.output)
