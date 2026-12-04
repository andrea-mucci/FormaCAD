"""Build a self-contained Gen-7 benchmark explorer from the released records."""

import argparse
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen7"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    summary, language, scale, repair, human = map(
        read, ("summary", "wording7", "whole7", "repair7", "human/source")
    )
    initial = read("wording7-initial")
    if any(initial[k] != language[k] for k in ("inputs_sha256", "weights")):
        raise ValueError("Wording runs must use identical inputs and weights")
    scores = OUT / "scores.jsonl"
    if digest(scores) != summary["scores_sha256"] or language["weights"] != summary["weights"]:
        raise ValueError("Changed benchmark or weights")
    weights = summary["weights"] | {
        "whole7_small.pt": scale["models"]["small"]["sha256"],
        "human7.pt": human["weights_sha256"],
    }
    if weights["whole7.pt"] != scale["models"]["large"]["sha256"] or any(
        digest(ROOT / "weights" / k) != v for k, v in weights.items()
    ):
        raise ValueError("Checkpoint mismatch")

    def table(headers, rows):
        def cells(tag, row):
            return "".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in row)

        return (
            "<table><thead><tr>"
            + cells("th", headers)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + cells("td", r) + "</tr>" for r in rows)
            + "</tbody></table>"
        )

    def score(v):
        return (
            "Pass"
            if v["ok"]
            else "Review required"
            if v.get("asked")
            else "Mismatch"
            if v["returned"]
            else "Refused"
        )

    sections = []

    def section(title, body, t):
        sections.append(f"<section><h2>{title}</h2><p>{body}</p>{t}</section>")

    section(
        "Does scaling help?",
        "Both networks trained on the same 3,840 synthetic requests. Each pass requires the expected editable graph and matching original and edited solids. Explicit rules can independently reconstruct the supported grammar.",
        table(
            ["Split", "Cases", "47K", "1.18M", "Rules"],
            [
                [k, v["n"], *[v[m]["edited"] for m in ("small", "large", "rules")]]
                for k, v in scale["totals"].items()
            ],
        ),
    )
    section(
        "What does the full pipeline return?",
        "Orders and wording reuse the two synthetic sets above. The next three rows rephrase four layouts. Refusal controls include impossible, incomplete and negated requests. New wording is AI-authored. After inspecting the initial run, we added support for pocket depth and explicit link wording. Final scores on these probes measure development progress. Route counts include every returned proposal.",
        table(
            [
                "Prompt family",
                "Cases",
                "Gen-6 passes",
                "Gen-7 initial",
                "Gen-7 final",
                "New neural",
                "New rules",
            ],
            [
                [
                    k,
                    v["n"],
                    v["gen6"]["passed"],
                    initial["totals"][k]["gen7"]["passed"],
                    v["gen7"]["passed"],
                    v["gen7"]["whole7"],
                    v["gen7"]["explicit7"],
                ]
                for k in ("orders", "wording", "labelled", "compact", "conversational", "refuse")
                for v in [language["totals"][k]]
            ],
        ),
    )
    stress = repair["gen6_stress"]
    section(
        "Which dimensions can move?",
        "Repairs require an explicit allowance and review. Each proposal passes geometry checks. No original is overwritten.",
        table(
            ["Experiment", "Verified", "Eligible"],
            [
                ["One driver, synthetic", repair["exhaustive_single"], repair["repairable"]],
                [
                    "Multiple drivers allowed, synthetic",
                    repair["bounded_grid"],
                    repair["repairable"],
                ],
                ["Earlier failed stress edits", stress["suggested"], stress["previous_failures"]],
            ],
        ),
    )
    h = human["summary"]
    section(
        "Does historical prose improve hints?",
        f"The optional question adviser learned from {h['train']} attributed excerpts. The generator received no new volunteer requests. Wrong hints count only suggestions the adviser actually offered.",
        table(
            ["Source", "Cases", "Old correct", "New correct", "Old wrong hints", "New wrong hints"],
            [
                [
                    name,
                    v["total"],
                    v["gen5"]["correct"],
                    v["gen7"]["correct"],
                    *[v[m]["offered"] - v[m]["offered_correct"] for m in ("gen5", "gen7")],
                ]
                for name, key in [
                    ("CadQuery", "test"),
                    ("FreeCAD", "external"),
                    ("OCCT", "occt_test"),
                ]
                for v in [h[key]]
            ],
        ),
    )
    joint = read("human/joint")
    if joint["program_sha256"] != weights["whole7.pt"] or joint["manifest_sha256"] != digest(
        OUT / "human/source.json"
    ):
        raise ValueError("Changed auxiliary experiment inputs")
    section(
        "What happens when the encoder learns from prose?",
        "Each pair uses the same seed and a new operation classifier. The updated copy also learns in the transformer encoder. The last column checks how many of the original synthetic programs still pass the evidence guard.",
        table(
            ["Seed", "Encoder", "Correct terms / 72", "Exact programs / 128"],
            [
                [
                    r["seed"],
                    "Updated" if r["update_encoder"] else "Frozen",
                    sum(v["correct"] for v in r["language"].values()),
                    sum(v["exact"] for v in r["after"].values()),
                ]
                for r in joint["runs"]
            ],
        ),
    )
    section(
        "Earlier benchmarks",
        f"Gen-7 ran on {summary['n']:,} earlier prompts. The comparison reused {summary['reused']:,} scores for unchanged graphs and ordered bindings. A pass can include a provisional choice. Direct counts cover designs that passed without a blocking question.",
        table(
            ["Suite", "Cases", "Gen-6 passes", "Gen-7 passes", "Gen-7 direct", "Wrong direct"],
            [
                [
                    k,
                    v["n"],
                    v["gen6"]["passed"],
                    v["gen7"]["passed"],
                    v["gen7"]["direct"],
                    v["gen7"]["silent_wrong"],
                ]
                for k, v in summary["suites"].items()
            ],
        ),
    )
    rows = [
        dict(suite=r["suite"], text=r["text"], old=score(r["gen6"]), new=score(r["gen7"]), detail=r)
        for r in language["rows"]
    ]
    for line in scores.read_text().splitlines():
        r = json.loads(line)
        rows.append(
            dict(
                suite="Earlier / " + r["suite"],
                text=r["prompt"],
                old=score(dict(r["gen6"], ok=r["gen6"]["passed"])),
                new=score(dict(r["gen7"], ok=r["gen7"]["passed"])),
                detail=r,
            )
        )
    template = Path(__file__).with_suffix(".html").read_text()
    return template.replace("<!--TABLES-->", "".join(sections)).replace(
        "/*DATA*/", json.dumps(rows, allow_nan=False).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render())
