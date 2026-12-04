"""Audit the paired CAD evidence and package all verified reference designs."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.hybrid_eval import RESULTS, admitted, rows, index, read  # noqa: E402
from cadbench.hybrid_data import digest, worker  # noqa: E402
from cadbench.hybrid_geometry import ARITY, compile_graph  # noqa: E402
from cadbench.hybrid_native import graph_digest  # noqa: E402
from cadbench.fixtures import write_json, write_rows  # noqa: E402


def bounds(tokens, values):
    # In this grammar cuts never touch the perimeter or remove the entire top.
    # Width, depth and overall height uniquely determine the world bounding box.
    w = values[int(tokens[1][1])]
    d = values[int(tokens[2][1])] if tokens[0] == "plate" else w
    i = 1 + ARITY[tokens[0]]
    h = values[int(tokens[i - 1][1])]
    extra = 0
    while i < len(tokens):
        op = tokens[i]
        if op in ("boss", "xposts", "yposts", "studs"):
            extra = max(extra, values[int(tokens[i + 2][1])])
        i += 1 + ARITY[op]
    return tuple(round(x, 6) for x in (w, d, h + extra))


def package(a):
    from cadbench.design import compare_shapes
    from cadbench.phase1 import read_shape

    worker()
    sources = [(a.data, a.native), (a.challenge, a.challenge_native)]
    raw = b"".join((root / "requests.jsonl").read_bytes() for root, _ in sources)
    requests = admitted(raw, read(RESULTS / "review.json"))
    groups = defaultdict(list)
    evidence = []
    comparisons = 0
    counts = Counter()
    tmp = a.output.with_suffix(".partial")
    with ZipFile(tmp, "x", compression=ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("requests.jsonl", raw)
        z.write(RESULTS / "review.json", "review.json")
        z.write(ROOT / "HYBRID_DATA.md", "README.md")
        for root, native in sources:
            checked = index(rows(root / "checked.jsonl"))
            saved = index(rows(native / "records.jsonl"))
            if checked.keys() != saved.keys():
                raise ValueError("incomplete native evidence")
            for key, r in checked.items():
                n = saved[key]
                folder = native / key
                graph = compile_graph(r["tokens"], r["values"])
                if (
                    not n["ok"]
                    or graph_digest(graph) != n["graph_sha256"]
                    or graph != r["graph"]
                    or read(folder / "design.json") != graph
                ):
                    raise ValueError("unverified graph " + key)
                expected = {"part.FCStd": n["native_sha256"], "part.py": n["program_sha256"]}
                for j, (probe, patch) in enumerate(
                    zip(n["checks"], [{}, *r["edits"]], strict=True)
                ):
                    if probe["edit"] != patch:
                        raise ValueError("changed edit")
                    expected[probe["step"]] = probe["sha256"]
                    values = [patch.get(f"p{i}", v) for i, v in enumerate(r["values"])]
                    ref = root / "refs" / key / ("nominal.brep" if j == 0 else "edit-0.brep")
                    if digest(ref.read_bytes()) != r["brep_sha256"][j]:
                        raise ValueError("changed reference")
                    groups[bounds(r["tokens"], values)].append(ref)
                for f in [*expected, "design.json", "native.json"]:
                    data = (folder / f).read_bytes()
                    if f in expected and digest(data) != expected[f]:
                        raise ValueError("changed artifact")
                    z.writestr(f"examples/{key}/{f}", data)
                z.writestr(
                    f"examples/{key}/recipe.json",
                    json.dumps(
                        {
                            k: r[k]
                            for k in ("id", "prompt", "values", "tokens", "edits", "edit_request")
                        },
                        indent=2,
                    )
                    + "\n",
                )
                evidence.append(
                    dict(**n, reference_hashes=r["brep_sha256"], oracle_checks=r["checks"])
                )
                counts[r["split"]] += 1
        if [r["id"] for r in evidence] != [r["id"] for r in requests]:
            raise ValueError("source alignment")
        for group in groups.values():
            for left, right in combinations(group, 2):
                comparisons += 1
                if compare_shapes(read_shape(left), read_shape(right))["status"] != "fail":
                    raise ValueError(f"duplicate or inconclusive solids {left} {right}")
        report = dict(
            designs=len(requests),
            states=sum(map(len, groups.values())),
            splits=dict(counts),
            equal_bounds_pairs_checked=comparisons,
            scope="Exact placed solids under the restricted grammar. Geometry comparisons for equal bounds. Rotations, scaling and design similarity are not deduplicated.",
            requests_sha256=digest(raw),
        )
        a.audit_dir.mkdir(parents=True, exist_ok=False)
        write_rows(a.audit_dir / "evidence.jsonl", evidence)
        write_json(a.audit_dir / "audit.json", report)
        for f in ("evidence.jsonl", "audit.json"):
            z.write(a.audit_dir / f, f)
    tmp.replace(a.output)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key, path in [
        ("data", "hybrid-data"),
        ("native", "hybrid-native"),
        ("challenge", "hybrid-challenge"),
        ("challenge-native", "challenge-native"),
    ]:
        p.add_argument("--" + key, type=Path, default=Path("runs") / path)
    p.add_argument("--audit-dir", type=Path, default=Path("runs/hybrid-audit"))
    p.add_argument("output", type=Path)
    package(p.parse_args())
