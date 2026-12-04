"""Local neural CAD conversation with reviewable alternatives for infeasible edits."""

import argparse
import json
from pathlib import Path

from . import affine, cad_request, chat10, dialog11, repair11
from .hybrid_native import require

HELP = """Enter one change per line. Bare lengths use millimetres. Try 'set hole Y to -8 mm',
'increase it by 1 mm' or 'link boss diameter to twice hole diameter plus 1 mm'.
Use undo to restore the last accepted design or cancel to drop a pending question.
/rank DESCRIPTION suggests independent fields using historical CAD language.
/fields lists current dimensions. /save writes the current request beside the session.
/fit TOLERANCE STEP searches near a refused numeric target in mm. For example,
/fit 5 0.5 checks up to 5 mm away in 0.5 mm increments. Inspect each change.
/apply N accepts a numbered alternative. /quit ends this session."""


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def run(state, root, read=input, write=print):
    root.mkdir(parents=True, exist_ok=False)
    write(HELP)
    while True:
        folder = chat10.snapshot(
            root, state, mode="gen11", route="Gen-11 conversation", review=dialog11.reviewed
        )
        write(state["reply"])
        if state["history"]:
            last = state["history"][-1]
            write("Interpreter · " + last["route"])
            for key, value in last["changed_mm"].items():
                write(f"  {key} → {value:g} mm")
        write(f"Resume from {folder / 'session.json'}")
        page = folder / "preview/review.html"
        if page.exists():
            write(page.resolve().as_uri())
        report = None
        searches = 0
        while True:
            try:
                text = read("Edit > ").strip()
            except (EOFError, KeyboardInterrupt):
                return state
            if not text:
                continue
            cmd, *args = text.split()
            try:
                if text == "/quit":
                    return state
                if text == "/help":
                    write(HELP)
                elif text == "/fields":
                    for key, value in sorted(affine.expand_parameters(state["request"]).items()):
                        linked = key in state["request"].get("relations", {})
                        write(f"{key} = {value:g} mm" + (" (linked)" if linked else ""))
                elif cmd == "/rank":
                    from . import human11

                    description = " ".join(args)
                    require(0 < len(description) <= 512, "Give a short field description.")
                    ranks = human11.suggestions(human11.load(), description, state["request"])
                    write(
                        "Suggested independent fields. Check the names before editing. No change applied."
                    )
                    for method in ("neural", "trigrams", "lexical"):
                        write(method + " · " + ", ".join(r["field"] for r in ranks[method][:3]))
                elif text == "/save":
                    path = folder / "request.json"
                    write_json(path, dialog11.reviewed(state))
                    write(f"Review before export · {path}")
                elif cmd == "/fit":
                    report = None
                    require(len(args) == 2, "Use /fit TOLERANCE STEP in mm.")
                    report = repair11.suggest(state, *args)
                    searches += 1
                    path = folder / f"search-{searches}.json"
                    write_json(path, report)
                    write(
                        f"Requested {report['field']} = {report['requested_mm']:g} mm. No change applied. Details in {path}"
                    )
                    if not report["choices"]:
                        write("No different verified value on this grid.")
                    for i, choice in enumerate(report["choices"], 1):
                        write(f"{i}. {choice['command']}")
                        for key, (before, after) in choice["changed_mm"].items():
                            write(f"  {key} · {before:g} → {after:g} mm")
                elif cmd == "/apply":
                    require(
                        report is not None and len(args) == 1, "Run /fit first and choose /apply N."
                    )
                    state = repair11.apply(state, report, int(args[0]))
                    break
                elif cmd.startswith("/"):
                    write("Unknown command. Enter /help.")
                else:
                    state = dialog11.turn(state, text)
                    break
            except (ValueError, OSError) as exc:
                write(str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--reviewed", type=Path)
    source.add_argument("--resume", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output
    try:
        if args.prompt is not None:
            proposal = cad_request.propose(args.prompt, "gen11")
            root.mkdir(parents=True, exist_ok=False)
            page = cad_request.review(proposal, root / "initial")
            print("Review", page.resolve().as_uri())
            if (
                proposal.get("clarification")
                or proposal.get("policy", {}).get("action") == "resolve"
            ):
                print("Resolve the choice, download the reviewed JSON and restart with --reviewed.")
                return
            if (
                input(
                    "Type accept for the unchanged proposal. For browser edits restart with --reviewed > "
                ).strip()
                != "accept"
            ):
                return
            state = dialog11.start(proposal["request"])
            root = root / "chat"
        elif args.resume:
            state = dialog11.load(args.resume)
        else:
            state = dialog11.start(json.loads(args.reviewed.read_text()))
        run(state, root)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    except (EOFError, KeyboardInterrupt):
        return


if __name__ == "__main__":
    main()
