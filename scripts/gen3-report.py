"""Render a standalone comparison with queryable predictions and replay checks."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadbench import bench3, gen2  # noqa: E402
from cadbench.hybrid_native import require  # noqa: E402


def render(output):
    root = bench3.OUT

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    report = read("summary")
    path = root / "scores.jsonl"
    require(bench3.b.digest(path) == report["scores_sha256"], "Changed comparison scores")
    rows = bench3.b.read(path)
    require(bench3.totals(rows)["suites"] == report["suites"], "Changed comparison totals")
    for suite in ("blind", "linear"):
        pack = read(suite)
        require(pack["weights"] == report["weights"], "Mismatched checkpoints")
        for r in pack["rows"]:
            rows.append(r | dict(suite=suite))
    replayed = 0
    for r in rows:
        for m, a in r["predictions"].items():
            if a.get("route") == "generated":
                require(gen2.replay(a) == a["request"], f"Changed program in {r['id']} {m}")
                replayed += 1
    data = json.dumps(
        dict(
            rows=rows,
            replayed=replayed,
            sharing=read("sharing"),
            transfer=read("transfer")["summary"],
        ),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    output.write_text(Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", data))
    print(f"Verified {replayed} generated proposals across {len(rows)} prompts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
