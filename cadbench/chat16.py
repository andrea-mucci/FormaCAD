"""Start, resume, review or export a replay-checked Gen-16 conversation."""

import argparse
import json
import os
from pathlib import Path

from . import affine, curve16, dialog16 as d, gen16, unified_geometry
from .hybrid_native import graph_digest, require


def record(s):
    return dict(
        version=16, initial=s["initial"], history=s["history"], state_digest=graph_digest(s)
    )


def load(path):
    data = json.loads(path.read_text())
    s = d.start(data["initial"])
    for item in data["history"]:
        s = d.turn(s, item["text"])
    require(record(s) == data, "Conversation differs from replay.")
    return s


def save(s, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        json.dump(record(s), stream, indent=2, allow_nan=False)


def display(s):
    q = s["current"]["request"]
    print(s["reply"])
    print("Dimensions in mm", json.dumps(affine.expand_parameters(q), sort_keys=True))
    print("Live links", json.dumps(q.get("relations", {}), sort_keys=True))
    for c in d.choices(s):
        label = "required" if c["required"] else "optional"
        print(
            f"{c['key']} ({label})",
            c["question"],
            "Options",
            ", ".join(c["options"]),
            "Suggested",
            c["suggested"] if len(c["options"]) > 1 else "confirmation needed",
        )
    if d.question(s):
        print(d.question(s))


def review(s, out):
    from . import cad_request

    a = s["current"]["proposal"]
    q = s["current"]["request"]
    require(
        not s["pending"] and s["status"] != "refused", "Finish or correct the edit before review."
    )
    if a is None:
        a = dict(
            mode="gen16",
            route="curve16" if d.curved(q) else "edited16",
            prompt="Edited design. Check the dimensions and live links.",
            request=q,
            bindings=[],
            questions=[],
            warnings=[],
            pending=[],
        )
    return cad_request.review(a, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    start = sub.add_parser("start")
    source = start.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--proposal", type=Path)
    start.add_argument("--output", type=Path, required=True)
    for name in ("say", "review", "export", "show"):
        cmd = sub.add_parser(name)
        cmd.add_argument("session", type=Path)
        if name == "say":
            cmd.add_argument("text")
        if name == "export":
            cmd.add_argument(
                "--reviewed",
                action="store_true",
                required=True,
                help="Confirm the displayed design",
            )
        if name != "show":
            cmd.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    try:
        if args.action == "start":
            proposal = (
                json.loads(args.proposal.read_text())
                if args.proposal
                else gen16.load().inspect(args.prompt)
            )
            s = d.start(proposal)
        else:
            s = load(args.session)
        if args.action == "say":
            s = d.turn(s, args.text)
        if args.action == "review":
            print(review(s, args.output))
            return
        if args.action == "export":
            q = d.reviewed(s)
            (curve16 if d.curved(q) else unified_geometry).export(q, args.output)
            print(args.output)
            return
        if args.action != "show":
            save(s, args.output)
        display(s)
        if s["status"] == "refused":
            raise SystemExit(2)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
