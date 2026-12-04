"""Replay both neural decoders and optionally check the distributed CAD files."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.hybrid_eval import RESULTS, admitted, replay, digest, index, read, rows  # noqa: E402
from cadbench.hybrid_geometry import compile_graph  # noqa: E402


def verify_dataset(path, requests):
    evidence = index(rows(RESULTS / "evidence.jsonl"))
    if evidence.keys() != requests.keys():
        raise ValueError("incomplete evidence")
    with ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("duplicate archive members")
        for name in ("requests.jsonl", "review.json", "audit.json", "evidence.jsonl"):
            if z.read(name) != (RESULTS / name).read_bytes():
                raise ValueError("manifest mismatch " + name)
        for key, r in requests.items():
            base = f"examples/{key}/"
            e = evidence[key]
            recipe = json.loads(z.read(base + "recipe.json"))
            fields = ("id", "prompt", "values", "tokens", "edits", "edit_request")
            if recipe != {k: r[k] for k in fields} or not e["ok"]:
                raise ValueError("unverified recipe " + key)
            if json.loads(z.read(base + "design.json")) != compile_graph(r["tokens"], r["values"]):
                raise ValueError("graph mismatch " + key)
            hashes = {"part.FCStd": e["native_sha256"], "part.py": e["program_sha256"]}
            if [c["edit"] for c in e["checks"]] != [{}, *r["edits"]]:
                raise ValueError("edit mismatch " + key)
            hashes.update({c["step"]: c["sha256"] for c in e["checks"]})
            for f, expected in hashes.items():
                if digest(z.read(base + f)) != expected:
                    raise ValueError("artifact mismatch " + base + f)
        if z.testzip() is not None:
            raise ValueError("archive CRC mismatch")
    print(f"Checked archived recipes, graphs and CAD artifact hashes for {len(requests)} designs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/hybrid.pt")
    p.add_argument("--dataset", type=Path)
    a = p.parse_args()
    raw = (RESULTS / "requests.jsonl").read_bytes()
    requests = index(admitted(raw, read(RESULTS / "review.json")))
    report = read(RESULTS / "model.json")
    saved = index(rows(RESULTS / "predictions.jsonl"))
    replay(raw, a.checkpoint, report, saved)
    scores = index(rows(RESULTS / "scores.jsonl"))
    if scores.keys() != saved.keys():
        raise ValueError("incomplete scores")
    for key, pred in saved.items():
        s = scores[key]
        if (
            s["split"] != requests[key]["split"]
            or s["results"]["constrained"]["tokens"] != pred["tokens"]
            or s["results"]["independent"]["tokens"] != pred["unconstrained"]
        ):
            raise ValueError("score input mismatch " + key)
    n = len(saved)
    print(f"Replayed both decoders on {n} prompts. Geometry was not recomputed.")
    if a.dataset:
        verify_dataset(a.dataset, requests)


if __name__ == "__main__":
    main()
