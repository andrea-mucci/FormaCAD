"""Turn text into a reviewable proposal, then export the reviewed design."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from . import binding, placement, position
from .hybrid import describe, export_request
from .language import ROOT, load_policy


def route(prompt):
    words = set(re.findall("[a-z]+", prompt.lower()))
    if words & {
        "counterbore",
        "counterbores",
        "countersink",
        "countersinks",
        "counterbored",
        "countersunk",
    }:
        raise ValueError("Use the structured machining compiler for stepped and conical seats.")
    if words & {"coordinate", "coordinates"} and "quarter" not in words:
        return "position"
    if words & {"slot", "slots", "elongated"} or re.search(r"[+-]\s*\d", prompt):
        return "position"
    if {"x", "y"} <= words and not words & {"quarter", "half", "pair", "corners", "span", "spans"}:
        return "position"
    return "binding"


def propose(prompt, mode="auto"):
    kind = route(prompt) if mode == "auto" else mode
    if kind == "position":
        return dict(
            mode=kind, prompt=prompt, review_required=True, **position.load().inspect(prompt)
        )
    old, _ = load_policy(ROOT / "weights/language.pt", binding.PREVIOUS / "policy.json")
    r = binding.predict(binding.load(), old, prompt)
    issues = []
    if not r["local"]["tokens"]:
        issues.append("Whole-prompt fallback. " + r["local"]["error"])
    elif not r["agreement"]:
        issues.append("The two parsers disagree. Check each feature and its dimensions.")
    if r["local"].get("unknown"):
        issues.append("Unfamiliar words include " + ", ".join(r["local"]["unknown"]) + ".")
    return dict(mode=kind, issues=issues, **r)


def review(proposal, folder):
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / "proposal.json"
    source.write_text(json.dumps(proposal, indent=2) + "\n")
    page = folder / "review.html"
    if proposal["mode"] == "position":
        template = (ROOT / "scripts/position-review.html").read_text()
        data = json.dumps(proposal, allow_nan=False).replace("<", "\\u003c")
        page.write_text(template.replace("/*PROPOSAL*/", data))
    else:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/review-editor.py"), str(source), str(page)],
            check=True,
        )
    return page


def export_reviewed(r, out, edits):
    if "openings" in r:
        request = dict(r, edits=list(r.get("edits", [])))
        for command in edits:
            key, value = command.split("=", 1)
            if key not in r["parameters"]:
                raise ValueError("Unknown placement parameter.")
            request["edits"].append({key: float(value)})
        return placement.export(request, out)
    tokens, values = r["tokens"], r["values"]
    return export_request(
        dict(
            tokens=tokens,
            values=values,
            operations=describe(tokens, values),
            source="reviewed recipe",
        ),
        edits,
        out,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("propose")
    q.add_argument("prompt")
    q.add_argument("--mode", choices=["auto", "binding", "position"], default="auto")
    q.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("export")
    e.add_argument("reviewed", type=Path)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--edit", action="append", default=[])
    a = p.parse_args()
    try:
        if a.action == "propose":
            proposal = propose(a.prompt, a.mode)
            page = review(proposal, a.output)
            print("Selected parser", proposal["mode"])
            print("Check every feature and dimension in", page)
        else:
            export_reviewed(json.loads(a.reviewed.read_text()), a.output, a.edit)
            print("Verified geometry", a.output / "part.FCStd")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
