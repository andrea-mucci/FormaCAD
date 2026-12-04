"""Render a portable FormaCAD benchmark explorer from the frozen run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/gen"


def render():
    s = json.loads((ROOT / "summary.json").read_text())
    rows = []
    for file, digest in s["sha256"].items():
        raw = (ROOT / file).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Changed evidence " + file)
        for line in raw.splitlines():
            r = json.loads(line)
            a = r["predictions"]["gen"]
            group = (
                "historical"
                if file == "scores.jsonl"
                else "negative"
                if file == "negative.jsonl"
                else r["group"]
            )
            ok = "request" not in a if group == "negative" else r["scores"]["gen"]["all_states"]
            rows.append(
                dict(
                    group=group,
                    id=r["id"],
                    prompt=r["prompt"],
                    correct=ok,
                    target=r.get("target"),
                    error=a.get("error"),
                    generated=a.get("generated"),
                    prediction=a.get("request"),
                    questions=a.get("questions"),
                )
            )
    affine = json.loads((ROOT / "affine.json").read_text())
    rows.extend(r | dict(group="affine") for r in affine)
    follow = json.loads((ROOT / "followup.json").read_text())
    data = json.dumps(
        dict(s=s, rows=rows, follow=follow), allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
