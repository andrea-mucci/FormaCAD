"""Complete a partial design, review its solid and edit it in a resumable conversation."""

import argparse
import json
from pathlib import Path

from . import cad_request, chat11, dialog11, draft13, search4


def clarify(state, root, read=input, write=print):
    root.mkdir(parents=True, exist_ok=False)
    turn = 0
    while True:
        path = root / f"answers-{turn:03}.json"
        chat11.write_json(path, state["trace"])
        write(f"Resume with --draft {path} and a new output directory.")
        if not state["missing"]:
            return draft13.proposal(state)
        write(state["question"])
        while True:
            text = read("Answer, undo or /quit > ").strip()
            if text == "/quit":
                return None
            try:
                state = draft13.turn(state, text)
                turn += 1
                break
            except ValueError as exc:
                write(str(exc))


def initial(prompt, root, read=input, write=print, *, long_weights=None, mode="gen13"):
    from . import gen13, human13

    backend = gen13
    if mode == "gen14":
        from . import gen14 as backend
    parser = backend.load(**({"long_weights": long_weights} if long_weights else {}))
    attempt = 0
    while True:
        try:
            if mode == "gen14" and backend.advanced14.eligible(prompt):
                if "?" in prompt:
                    from . import clarify14

                    return clarify14.collect(parser, prompt, root, read, write)
                return parser.inspect(prompt)
            if draft13.dedicated(prompt):
                partial = draft13.rebuild(prompt)
            else:
                return parser.inspect(prompt)
        except ValueError as exc:
            # Suggestions are never used to assign a dimension. A replacement
            # prompt must stand on its own, with the earlier attempt kept locally.
            hints = human13.suggest(prompt) if len(prompt) <= 6000 else []
            root.parent.mkdir(parents=True, exist_ok=True)
            path = root.parent / f"unresolved-{attempt:03}.json"
            chat11.write_json(path, dict(prompt=prompt, error=str(exc), hints=hints))
            write(str(exc))
            for item in hints:
                write(item["question"])
            write(
                f"Saved the unresolved request in {path}. Restate the whole design. Use ? for missing dimensions."
            )
            write("Example · Plate 100 x 60 x 8 mm. Hole at (0,0) diameter ?.")
            prompt = read("Replacement request or /quit > ").strip()
            if prompt == "/quit":
                return None
            attempt += 1
        else:
            return clarify(partial, root, read, write)


def approve(a, root, read=input, write=print):
    page = cad_request.review(a, root)
    write(page.resolve().as_uri())
    if a.get("clarification") or a.get("policy", {}).get("action") == "resolve":
        options = [search4.describe(item) for item in a["candidates"]]
        keys = sorted(set().union(*options))
        differences = [k for k in keys if len({row.get(k) for row in options}) > 1]
        if a.get("clarification"):
            write(a["clarification"]["question"])
        for item, row in zip(a["candidates"], options, strict=True):
            details = ", ".join(f"{k} = {row.get(k, 'absent')}" for k in differences)
            write(f"{item['id']}. {details or item['source']}")
        while True:
            text = read("Choose an interpretation by number or /quit > ")
            if text == "/quit":
                return None
            try:
                chosen = search4.answer(a, int(text))
                break
            except ValueError as exc:
                write(str(exc))
        a = chosen
        write(cad_request.review(a, root / "chosen").resolve().as_uri())
    if (
        read(
            "Type accept for this proposal, or restart with --reviewed for browser edits > "
        ).strip()
        == "accept"
    ):
        return dialog11.start(a["request"])
    return None


def main(*, mode="gen13"):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--draft", type=Path)
    group.add_argument("--reviewed", type=Path)
    group.add_argument("--resume", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--long-weights", type=Path, help="Local matching reader checkpoint for a new prompt"
    )
    args = p.parse_args()
    if args.long_weights and args.prompt is None:
        p.error("--long-weights requires --prompt")
    root = args.output
    try:
        root.mkdir(parents=True, exist_ok=False)
        if args.resume:
            state = dialog11.load(args.resume)
        elif args.reviewed:
            state = dialog11.start(json.loads(args.reviewed.read_text()))
        else:
            if args.draft:
                saved = json.loads(args.draft.read_text())
                if mode == "gen14" and "advanced" in saved:
                    from . import clarify14, gen14

                    a = clarify14.collect(gen14.load(), root=root / "draft", **saved["advanced"])
                else:
                    a = clarify(draft13.rebuild(**saved), root / "draft")
            else:
                a = initial(args.prompt, root / "draft", long_weights=args.long_weights, mode=mode)
            state = approve(a, root / "initial") if a else None
        if state:
            chat11.run(state, root / "chat", mode=mode)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    except (EOFError, KeyboardInterrupt):
        return


if __name__ == "__main__":
    main()
