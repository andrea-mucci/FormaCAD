"""Verify released result digests and build an offline comparison explorer."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import bench6 as b, blind6  # noqa: E402
from cadbench.hybrid_native import require  # noqa: E402

OUT = ROOT / "results/gen6"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def records(advanced):
    report = read("advanced" if advanced else "summary")
    path = OUT / ("advanced.jsonl" if advanced else "scores.jsonl")
    versions = ("gen5", "whole", "gen6") if advanced else ("gen5", "gen6")
    rows = b.b.read(path)
    require(all(report[k] == v for k, v in b.manifest().items()), "Changed model manifest")
    require(
        report["scores_sha256"] == b.b.digest(path)
        and len(rows) == report["n"]
        and b.totals(rows, versions) == report["suites"],
        "Changed scores",
    )
    if advanced:
        require(
            report["inputs_sha256"] == b.b.fingerprint(list(b.advanced_cases())),
            "Changed advanced inputs",
        )
    for r in rows:
        info = {k: r[k] for k in ("suite", "task", "id", "prompt")}
        for model in versions:
            a = r[model]
            pred = a.get("prediction", r if model == "gen6" else {})
            extra = r.get("prediction", {}) if not advanced and model == "gen6" else {}
            detail = {
                k: v
                for k, v in (extra | pred).items()
                if k
                in (
                    "route",
                    "trace",
                    "policy",
                    "feedback",
                    "normalization",
                    "error",
                    "question",
                    "clarification",
                )
                and v
            }
            info[model] = {k: a[k] for k in ("passed", "asked", "returned")} | dict(detail=detail)
        yield info


def render(output):
    rows = [*records(False), *records(True)]
    independent = read("blind6")
    require(independent["input_sha256"] == blind6.DIGEST, "Different wording test")
    for case, r in zip(blind6.inputs(), independent["cases"], strict=True):
        require(all(r[k] == v for k, v in case.items()), "Changed wording")
        info = dict(suite="independent", task=r["task"], id=r["id"], prompt=r["prompt"])
        for version in ("gen5", "strict", "gen6"):
            a = r[version]
            info["whole" if version == "strict" else version] = dict(
                passed=a["ok"],
                asked=bool(a.get("question")),
                returned="selected" in a,
                detail={k: a[k] for k in ("route", "error", "question") if k in a},
            )
        rows.append(info)
    weights = b.manifest()["weights"]
    for name in ("whole6", "feedback6", "ask6"):
        require(read(name)["weights_sha256"] == weights[name + ".pt"], "Changed component weights")
    data = dict(
        rows=rows,
        history=read("summary")["suites"]["historical/design"],
        risk=read("feedback6")["methods"],
        test=independent["totals"],
    )
    template = Path(__file__).with_suffix(".html").read_text()
    output.write_text(
        template.replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
