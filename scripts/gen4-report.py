"""Build the offline explorer and check replayable primary programs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import bench4 as b, gen4  # noqa: E402
from cadbench.hybrid_native import require  # noqa: E402


def render(output):
    root = ROOT / "results/gen4"

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    report = read("summary")
    path = root / "scores.jsonl"
    require(b.b.digest(path) == report["scores_sha256"], "Changed scores")
    rows = b.b.read(path)
    require(b.totals(rows)["suites"] == report["suites"], "Changed totals")
    fresh = read("fresh")
    require(fresh["weights"] == report["weights"], "Different challenge weights")
    rows.extend(r | dict(suite="fresh") for r in fresh["rows"])
    replayed = 0
    for r in rows:
        a = r["predictions"]["gen4"]
        if a.get("route") in ("generated", "stock"):
            require(gen4.replay(a) == a["request"], f"Replay mismatch {r['id']}")
            replayed += 1
    payload = dict(
        rows=rows,
        replayed=replayed,
        human=read("human/source")["summary"],
        control=read("control")["rows"],
    )
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", data))
    print(f"Replayed {replayed} primary Gen-4 programs across {len(rows)} prompts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
