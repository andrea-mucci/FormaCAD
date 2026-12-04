"""Run a local editing conversation with replayable snapshots and offline previews."""

import argparse
import json
from pathlib import Path

from . import affine, cad_request, dialog10


def snapshot(
    root,
    state,
    *,
    mode="gen10",
    route="Reviewed design with rule-based edits",
    review=dialog10.reviewed,
):
    folder = root / f"turn-{len(state['history']):03d}"
    folder.mkdir()
    (folder / "session.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    if state["pending"] or state["status"] == "refused":
        return folder
    transcript = "\n\n".join(
        f"{i}. {row['text']}\n{row['reply']}" for i, row in enumerate(state["history"], 1)
    )
    cad_request.review(
        dict(
            mode=mode,
            route=route,
            prompt=transcript or "Starting design",
            request=review(state),
            warnings=[
                "This is a snapshot. Browser edits apply to the downloaded design only. Start another chat from that file to continue with those changes. Browser downloads clear saved edit trials. Use dialog10 save to preserve them."
                if mode == "gen10"
                else "This is a snapshot. Browser downloads start a separate design and clear saved edit trials. Use /save in the terminal to preserve them."
            ],
        ),
        folder / "preview",
    )
    return folder


def run(state, root, read=input, write=print):
    root.mkdir(parents=True, exist_ok=False)
    write("Enter one edit per line. Use undo, cancel, /fields, /help or /quit.")
    while True:
        folder = snapshot(root, state)
        write(state["reply"])
        if state["history"]:
            for key, value in state["history"][-1]["changed_mm"].items():
                write(f"  {key} → {value:g} mm")
        write(f"Resume from {folder / 'session.json'}")
        page = folder / "preview/review.html"
        if page.exists():
            write(f"Review or download the current design at {page.resolve().as_uri()}")
        while True:
            try:
                text = read("Edit > ").strip()
            except (EOFError, KeyboardInterrupt):
                return state
            if text == "/quit":
                return state
            if text == "/help":
                write(
                    "Try set hole y to -8 mm, increase it by 1 mm, link boss diameter to twice hole diameter plus 1 mm, or unlink boss diameter. Bare lengths use mm. Answer a question with a listed field or cancel."
                )
            elif text == "/fields":
                values = affine.expand_parameters(state["request"])
                for key, value in sorted(values.items()):
                    link = state["request"].get("relations", {}).get(key)
                    write(f"{key} = {value:g} mm" + (" (linked)" if link else ""))
            elif text:
                state = dialog10.turn(state, text)
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--reviewed", type=Path)
    sources.add_argument("--resume", type=Path)
    sources.add_argument(
        "--prompt", help="Generate an initial design with Gen-10 and review it first."
    )
    p.add_argument("--output", type=Path, required=True, help="New private directory")
    args = p.parse_args()
    try:
        root = args.output
        if args.prompt is not None:
            proposal = cad_request.propose(args.prompt, "gen10")
            root.mkdir(parents=True, exist_ok=False)
            page = cad_request.review(proposal, root / "initial")
            print("Open", page.resolve().as_uri())
            if (
                proposal.get("clarification")
                or proposal.get("policy", {}).get("action") == "resolve"
            ):
                print(
                    "Resolve the choice in the review page and start with --reviewed in a new directory."
                )
                return
            print("For browser changes, download the reviewed file and start with --reviewed.")
            if input("Type accept to edit the unchanged proposal here > ").strip() != "accept":
                return
            state = dialog10.start(proposal["request"])
            root = root / "chat"
        elif args.resume:
            state = dialog10.load(args.resume)
        else:
            state = dialog10.start(json.loads(args.reviewed.read_text()))
        run(state, root)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
    except (EOFError, KeyboardInterrupt):
        return


if __name__ == "__main__":
    main()
