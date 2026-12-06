"""Turn text into a reviewable proposal, then export the reviewed design."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from . import binding, placement, position, position_plus, relative, relative_plus, machining, seat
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
        return "seat"
    if (
        "quarter" not in words
        and not words
        & {
            "slot",
            "slots",
            "elongated",
            "post",
            "posts",
            "peg",
            "pegs",
            "boss",
            "studs",
            "pocket",
            "disk",
            "disc",
        }
        and (
            words
            & {
                "edge",
                "edges",
                "inset",
                "insets",
                "inward",
                "mirror",
                "mirrored",
                "reflect",
                "reflected",
                "symmetric",
                "symmetrical",
                "reversing",
                "symmetry",
                "offset",
                "offsets",
            }
            or ("from" in words and bool(words & {"left", "right", "top", "bottom"}))
            or {"leave", "between"} <= words
            or {"center", "based"} <= words
        )
    ):
        return "relative"
    if words & {"coordinate", "coordinates"} and "quarter" not in words:
        return "position"
    if words & {"slot", "slots", "elongated"} or re.search(r"[+-]\s*\d", prompt):
        return "position"
    if {"x", "y"} <= words and not words & {"quarter", "half", "pair", "corners", "span", "spans"}:
        return "position"
    return "binding"


def propose(prompt, mode="auto"):
    kind = route(prompt) if mode == "auto" else mode
    if kind == "gen16":
        from . import gen16

        return gen16.load().inspect(prompt)
    if kind == "gen15":
        from . import gen15

        return gen15.load().inspect(prompt)
    if kind in ("gen14", "gen14-whole"):
        from . import gen14

        return gen14.load(strict=kind.endswith("-whole")).inspect(prompt)
    if kind in ("gen13", "gen13-whole"):
        from . import gen13

        return gen13.load(strict=kind.endswith("-whole")).inspect(prompt)
    if kind in ("gen12", "gen12-whole"):
        from . import gen12

        return gen12.load(strict=kind == "gen12-whole").inspect(prompt)
    if kind in ("gen11", "gen11-whole"):
        from . import gen11

        return gen11.load(strict=kind == "gen11-whole").inspect(prompt)
    if kind in ("gen10", "gen10-whole"):
        from . import gen10

        return gen10.load(strict=kind == "gen10-whole").inspect(prompt)
    if kind in ("gen9", "gen9-whole"):
        from . import gen9

        return gen9.load(strict=kind == "gen9-whole").inspect(prompt)
    if kind in ("gen8", "gen8-whole"):
        from . import gen8

        return gen8.load(strict=kind == "gen8-whole").inspect(prompt)
    if kind in ("gen7", "gen7-whole"):
        from . import gen7

        return gen7.load(strict=kind == "gen7-whole").inspect(prompt)
    if kind in ("gen6", "gen6-whole"):
        from . import gen6

        return gen6.load(strict=kind == "gen6-whole").inspect(prompt)
    if kind == "gen5":
        from . import gen5

        return gen5.load().inspect(prompt)
    if kind == "gen4":
        from . import gen4

        return gen4.load().inspect(prompt)
    if kind in ("gen3", "gen3-strict"):
        from . import gen3

        return gen3.load(strict=kind == "gen3-strict").inspect(prompt)
    if kind in ("gen2", "gen2-strict"):
        from . import gen2

        return gen2.load(strict=kind == "gen2-strict").inspect(prompt)
    if kind == "gen":
        from . import gen

        return gen.load().inspect(prompt)
    if kind == "context-language":
        from . import context, context_language

        return context_language.inspect(context.load(), prompt)
    if kind in ("context", "context-ranked"):
        from . import context

        return context.load(symbolic=kind == "context-ranked").inspect(prompt) | dict(mode=kind)
    if kind in ("frame-checked", "frame-cnn-checked"):
        from . import frame, axis_check

        return axis_check.Checked(
            frame.CONTROL if kind == "frame-cnn-checked" else frame.WEIGHTS
        ).inspect(prompt)
    if kind in ("frame", "frame-cnn"):
        from . import frame

        return frame.load(frame.CONTROL if kind == "frame-cnn" else frame.WEIGHTS).inspect(prompt)
    if kind == "general":
        from . import general

        return general.load().inspect(prompt)
    if kind == "unified":
        from . import unified

        return unified.load().inspect(prompt)
    if kind in ("position", "position-original", "relative", "relative-original", "seat"):
        parser = {
            "position": position_plus,
            "position-original": position,
            "relative": relative_plus,
            "relative-original": relative,
            "seat": seat,
        }[kind]
        return dict(mode=kind, prompt=prompt, review_required=True, **parser.load().inspect(prompt))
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


def embedded(data):
    return json.dumps(data, allow_nan=False).replace("<", "\\u003c")


def chooser(proposal, template):
    from .search4 import clarify

    automatic = not proposal.get("clarification")
    selected = proposal["selection"]["selected"] if automatic else None
    question = proposal.get("clarification") or clarify(proposal["candidates"])
    candidates = {a["id"]: a for a in proposal["candidates"]}
    options = []
    for option in question["options"]:
        a = candidates[option["id"]]
        if proposal.get("policy"):
            a = a | dict(policy=proposal["policy"])
        if automatic:
            if a["id"] == selected:
                a["questions"] = proposal["questions"]
        geometry = a["geometry"]
        detail = f"{geometry['volume_mm3']:,.2f} mm³ · {geometry['faces']} faces"
        if geometry.get("probe", {}).get("ok") is False:
            detail += " · trial width edit failed"
        page = template.replace(
            "/*PROPOSAL*/",
            embedded(
                a
                | dict(selection=proposal["selection"] | dict(selected=a["id"], source=a["source"]))
            ),
        )
        options.append(option | dict(page=page, detail=detail))
    wrapper = (ROOT / "scripts/choose4.html").read_text()
    return wrapper.replace(
        "/*DATA*/",
        embedded(
            dict(
                prompt=proposal["prompt"],
                question=question["question"],
                options=options,
                selected=selected,
            )
        ),
    )


def review(proposal, folder):
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / "proposal.json"
    source.write_text(json.dumps(proposal, indent=2) + "\n")
    page = folder / "review.html"
    if proposal.get("route") == "curve16":
        from . import curve16

        page.write_text(curve16.review_html(proposal["request"]))
        return page
    if proposal["mode"] != "binding":
        page_name = (
            "feature-review.html"
            if proposal["mode"] in ("seat", "relative", "relative-original")
            else "position-review.html"
        )
        if proposal["mode"] in (
            "unified",
            "general",
            "context",
            "context-ranked",
            "context-language",
            "gen",
            "gen2",
            "gen2-strict",
            "gen3",
            "gen3-strict",
            "gen4",
            "gen5",
            "gen6",
            "gen6-whole",
            "gen7",
            "gen7-whole",
            "gen8",
            "gen8-whole",
            "gen9",
            "gen9-whole",
            "gen10",
            "gen10-whole",
            "gen11",
            "gen11-whole",
            "gen12",
            "gen12-whole",
            "gen13",
            "gen13-whole",
            "gen14",
            "gen14-whole",
            "gen15",
            "gen16",
            "frame",
            "frame-checked",
            "frame-cnn-checked",
        ):
            page_name = "unified-review.html"
        template = (ROOT / "scripts" / page_name).read_text()
        data = json.dumps(proposal, allow_nan=False).replace("<", "\\u003c")
        page.write_text(
            chooser(proposal, template)
            if proposal.get("clarification")
            or (
                proposal.get("policy", {}).get("action") == "resolve"
                and len(proposal.get("candidates", [])) > 1
            )
            else template.replace("/*PROPOSAL*/", data)
        )
    else:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/review-editor.py"), str(source), str(page)],
            check=True,
        )
    return page


def export_reviewed(r, out, edits):
    if r.get("simulation"):
        raise ValueError("Review and confirm the original proposal before exporting suggestions.")
    if r.get("pending"):
        raise ValueError("Resolve the outstanding questions before export.")
    if r.get("mode") in ("gen15", "gen16"):
        raise ValueError("Review the proposal and export the downloaded reviewed.json.")
    if any(key in r for key in ("openings", "holes", "pattern", "features")):
        compiler = relative if "pattern" in r else machining if "holes" in r else placement
        if "features" in r:
            from . import unified_geometry

            compiler = unified_geometry
        request = dict(r, edits=list(r.get("edits", [])))
        for command in edits:
            key, value = command.split("=", 1)
            if key not in r["parameters"]:
                raise ValueError("Unknown placement parameter.")
            request["edits"].append({key: float(value)})
        return compiler.export(request, out)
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


def show_review(proposal, output):
    page = review(proposal, output)
    print("Selected parser", proposal["mode"])
    for question in proposal.get("questions", []):
        print(question)
    for option in (proposal.get("clarification") or {}).get("options", []):
        print(option["id"], option["label"])
    if proposal.get("route") == "sections15":
        trace = proposal["trace"]
        for choice in trace["choices"]:
            status = "required" if choice["required"] else "optional"
            if choice["key"] in trace["answers"]:
                status = "answered " + trace["answers"][choice["key"]]
            print(choice["key"], f"({status})", " / ".join(choice["options"]))
        if trace["choices"]:
            print("Use clarify with", output / "proposal.json", "and --answers to update choices.")
    if proposal.get("route") == "curve16":
        print(
            "Start an editable session with python -m cadbench.chat16 start --proposal",
            output / "proposal.json",
            "--output session.json",
        )
    print("Check every feature and dimension in", page)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("propose")
    q.add_argument("prompt")
    q.add_argument(
        "--mode",
        choices=[
            "auto",
            "unified",
            "general",
            "context",
            "context-ranked",
            "context-language",
            "gen",
            "gen2",
            "gen2-strict",
            "gen3",
            "gen3-strict",
            "gen4",
            "gen5",
            "gen6",
            "gen6-whole",
            "gen7",
            "gen7-whole",
            "gen8",
            "gen8-whole",
            "gen9",
            "gen9-whole",
            "gen10",
            "gen10-whole",
            "gen11",
            "gen11-whole",
            "gen12",
            "gen12-whole",
            "gen13",
            "gen13-whole",
            "gen14",
            "gen14-whole",
            "gen15",
            "gen16",
            "frame",
            "frame-cnn",
            "frame-checked",
            "frame-cnn-checked",
            "binding",
            "position",
            "position-original",
            "relative",
            "relative-original",
            "seat",
        ],
        default="auto",
    )
    q.add_argument("--output", type=Path, required=True)
    q.add_argument(
        "--segment-weights", type=Path, help="Local Gen-4 through Gen-12 boundary checkpoint"
    )
    q.add_argument(
        "--intent-weights", type=Path, help="Local Gen-4 through Gen-12 clarification checkpoint"
    )
    q.add_argument("--whole-weights", type=Path, help="Local Gen-7 multi-feature checkpoint")
    q.add_argument("--language-weights", type=Path, help="Local Gen-8 conversational checkpoint")
    q.add_argument("--reference-weights", type=Path, help="Local Gen-9 cross-feature checkpoint")
    q.add_argument("--dimension-weights", type=Path, help="Local Gen-10 dimension checkpoint")
    q.add_argument(
        "--long-weights",
        type=Path,
        help="Local long program checkpoint matching Gen-11 through Gen-14",
    )
    q.add_argument("--section-weights", type=Path, help="Local Gen-15 section checkpoint")
    q.add_argument("--answers", help="Gen-15 JSON object mapping field names to choices")
    clarify = sub.add_parser("clarify", help="Answer named questions in a Gen-15 proposal")
    clarify.add_argument("proposal", type=Path)
    clarify.add_argument(
        "--answers", required=True, help="JSON object mapping field names to choices"
    )
    clarify.add_argument(
        "--section-weights",
        type=Path,
        help="Optionally verify that this checkpoint reproduces the saved predictions",
    )
    clarify.add_argument("--output", type=Path, required=True)
    repair = sub.add_parser("repair", help="Review bounded changes to a Gen-7 multi-feature prompt")
    repair.add_argument("prompt")
    repair.add_argument(
        "--allow", required=True, help="JSON mapping editable drivers to permitted alternatives"
    )
    repair.add_argument("--whole-weights", type=Path)
    repair.add_argument("--output", type=Path, required=True)
    answer = sub.add_parser("answer", help="Select a numbered interpretation for review")
    answer.add_argument("proposal", type=Path)
    answer.add_argument("--choice", type=int, required=True)
    answer.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("export")
    e.add_argument("reviewed", type=Path)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--edit", action="append", default=[])
    a = p.parse_args()
    try:
        if a.action == "propose":
            if a.mode not in ("gen15", "gen16") and (a.answers is not None or a.section_weights):
                raise ValueError(
                    "Use --mode gen15 or gen16 for named answers or a section checkpoint."
                )
            if a.mode in ("gen15", "gen16"):
                from . import gen15, gen16

                reader = gen16 if a.mode == "gen16" else gen15

                options = {
                    key: value
                    for key, value in vars(a).items()
                    if key.endswith("_weights") and value is not None
                }
                answers = json.loads(a.answers) if a.answers is not None else None
                if a.answers is not None and not isinstance(answers, dict):
                    raise ValueError("Supply a JSON object of answers.")
                proposal = reader.load(**options).inspect(a.prompt, answers=answers)
            elif (
                a.segment_weights
                or a.intent_weights
                or a.whole_weights
                or a.language_weights
                or a.long_weights
                or a.dimension_weights
                or a.reference_weights
            ):
                from . import gen4, gen5, gen6, gen7

                options = dict(segment_weights=a.segment_weights, intent_weights=a.intent_weights)
                if a.mode in (
                    "gen11",
                    "gen11-whole",
                    "gen12",
                    "gen12-whole",
                    "gen13",
                    "gen13-whole",
                    "gen14",
                    "gen14-whole",
                ):
                    from . import gen11, gen12, gen13, gen14

                    parser = {"gen11": gen11, "gen12": gen12, "gen13": gen13, "gen14": gen14}[
                        a.mode.split("-")[0]
                    ]
                    options.update(strict=a.mode.endswith("-whole"))
                    earlier = (
                        "whole_weights",
                        "language_weights",
                        "reference_weights",
                        "dimension_weights",
                    )
                    if options["strict"] and any(getattr(a, k) for k in earlier):
                        raise ValueError(f"{a.mode} uses --long-weights.")
                    for key in (*earlier, "long_weights"):
                        if getattr(a, key):
                            options[key] = getattr(a, key)
                elif a.long_weights:
                    raise ValueError("Use a Gen-11 through Gen-14 mode for --long-weights.")
                elif a.mode in ("gen10", "gen10-whole"):
                    from . import gen10

                    parser = gen10
                    options.update(strict=a.mode == "gen10-whole")
                    if options["strict"] and (
                        a.whole_weights or a.language_weights or a.reference_weights
                    ):
                        raise ValueError("gen10-whole uses --dimension-weights.")
                    for key in (
                        "whole_weights",
                        "language_weights",
                        "reference_weights",
                        "dimension_weights",
                    ):
                        if getattr(a, key):
                            options[key] = getattr(a, key)
                elif a.dimension_weights:
                    raise ValueError(
                        "Use gen10, gen10-whole, gen11, gen12, gen13 or gen14 for --dimension-weights."
                    )
                elif a.mode in ("gen9", "gen9-whole"):
                    from . import gen9

                    parser = gen9
                    options.update(strict=a.mode == "gen9-whole")
                    if options["strict"] and (a.whole_weights or a.language_weights):
                        raise ValueError("gen9-whole uses --reference-weights.")
                    for key in ("whole_weights", "language_weights", "reference_weights"):
                        if getattr(a, key):
                            options[key] = getattr(a, key)
                elif a.reference_weights:
                    raise ValueError(
                        "Use gen9, gen9-whole, gen10, gen11, gen12, gen13 or gen14 for --reference-weights."
                    )
                elif a.mode in ("gen8", "gen8-whole"):
                    from . import gen8

                    parser = gen8
                    options.update(strict=a.mode == "gen8-whole")
                    if a.language_weights:
                        options.update(language_weights=a.language_weights)
                    if a.whole_weights:
                        if options["strict"]:
                            raise ValueError("gen8-whole uses --language-weights.")
                        options.update(whole_weights=a.whole_weights)
                elif a.language_weights:
                    raise ValueError(
                        "Use gen8, gen8-whole, gen9, gen10, gen11, gen12, gen13 or gen14 for --language-weights."
                    )
                elif a.mode in ("gen7", "gen7-whole"):
                    parser = gen7
                    options.update(strict=a.mode == "gen7-whole")
                    if a.whole_weights:
                        options.update(whole_weights=a.whole_weights)
                elif a.whole_weights or a.mode not in ("gen4", "gen5", "gen6"):
                    raise ValueError(
                        "Use gen4 through gen14 for local models and gen7, gen7-whole, gen8, gen9, gen10, gen11, gen12, gen13 or gen14 for --whole-weights."
                    )
                else:
                    parser = {"gen4": gen4, "gen5": gen5, "gen6": gen6}[a.mode]
                proposal = parser.load(**options).inspect(a.prompt)
            else:
                proposal = propose(a.prompt, a.mode)
            show_review(proposal, a.output)
        elif a.action == "clarify":
            from . import gen15, gen16

            saved = json.loads(a.proposal.read_text())
            reader = gen16 if saved.get("mode") == "gen16" else gen15
            proposal = reader.answer(saved, json.loads(a.answers), weights=a.section_weights)
            show_review(proposal, a.output)
        elif a.action == "repair":
            from . import gen7

            options = {"whole_weights": a.whole_weights} if a.whole_weights else {}
            result = gen7.repair_prompt(a.prompt, json.loads(a.allow), a.output, **options)
            print(result["status"], a.output / "report.json")
            if result["status"] != "unresolved":
                print("Review before export", a.output / "review/review.html")
        elif a.action == "answer":
            from .search4 import answer as resolve_choice

            selected = resolve_choice(json.loads(a.proposal.read_text()), a.choice)
            print("Review the selected design in", review(selected, a.output))
        else:
            export_reviewed(json.loads(a.reviewed.read_text()), a.output, a.edit)
            print("Verified geometry", a.output / "part.FCStd")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
