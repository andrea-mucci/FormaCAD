"""Compare an isolated rebuild to separately retained local evidence. Print counts only."""

import argparse
import hashlib
import json
from pathlib import Path

from formacad.cli.rebuild_cuts import hashes
from formacad.data.private_io import read_unique


def checked(root):
    actual = hashes(root)
    if actual != read_unique(root / "receipt.json"):
        raise ValueError("invalid local receipt")
    return actual


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def compare(results, cuts, panel, study, review):
    current = results / "cuts"
    if current.samefile(cuts):
        raise ValueError("supply a separate reference")
    rebuilt = checked(current)
    if rebuilt != checked(cuts) or any((current / key).samefile(cuts / key) for key in rebuilt):
        raise ValueError("different training artifacts")
    pairs = [
        ("panel", panel, "manifest.json"),
        ("study", study, "summary.json"),
        ("study", study, "evidence.json"),
        ("review", review, "summary.json"),
    ]
    for folder, reference, name in pairs:
        new, old = results / folder / name, reference / name
        if new.samefile(old) or digest(new) != digest(old):
            raise ValueError("missing independent match")
    return dict(training_artifacts=len(rebuilt), evaluation_artifacts=len(pairs), identical=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "cuts", "panel", "study", "review"):
        parser.add_argument(key, type=Path)
    try:
        result = compare(**vars(parser.parse_args()))
    except Exception:
        parser.exit(1, "Comparison failed. Check the separate references and completed rebuild.\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
