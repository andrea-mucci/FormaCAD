"""Compare complete advanced designs on fixed rephrasings, choices and contradictions."""

import argparse
from pathlib import Path
from . import bench5 as b, compose5_cases as cases, gen4
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph, oracle


def reference(text):
    a = b.model("gen4").inspect(text)
    require(
        not a.get("clarification") and gen4.replay(a) == a["request"], "Invalid canonical reference"
    )
    return a["request"]


def score(r, a, targets):
    q = a.get("clarification")
    if r["group"] == "reject":
        return "request" not in a
    if r["group"] == "ask":
        options = (q or {}).get("options", [])
        ids = {o["id"] for o in options}
        offered = [c["request"] for c in a.get("candidates", []) if c["id"] in ids]
        return bool(
            q
            and q["required"]
            and len(set(o["label"] for o in options)) == 2
            and len(offered) == 2
            and all(t in offered for t in targets)
        )
    if q or a.get("request") != targets[0]:
        return False
    graph = compile_graph(a["request"])
    return all(
        compare_shapes(build(graph, edit or None)[0], oracle(targets[0], edit))["ok"]
        for edit in ({}, r["edit"])
    )


def evaluate():
    b.b.worker()
    rows = []
    for r in cases.cases():
        targets = [
            reference(t) for t in r.get("answers", [r["reference"]] if "reference" in r else [])
        ]
        row = r | dict(
            suite="composition", task=r["group"] if r["group"] in ("ask", "reject") else "design"
        )
        for version in ("gen4", "gen5"):
            a = b.predict(version, r["prompt"])
            row[version] = b.decision(a, score(r, a, targets)) | dict(
                error=a.get("error"),
                operations=a.get("neural_operations", []),
                question=a.get("clarification"),
                request=a.get("request"),
            )
        rows.append(row)
        print(r["id"], *[row[m]["passed"] for m in ("gen4", "gen5")], flush=True)
    return dict(
        inputs_sha256=b.b.fingerprint(list(cases.cases())),
        weights=b.manifest()["weights"],
        summary=b.totals(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    b.old.bench3.dump(p.parse_args().output, evaluate())
