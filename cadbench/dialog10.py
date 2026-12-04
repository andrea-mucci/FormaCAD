"""Replayable, geometry-checked follow-ups on a reviewed plate request."""

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import re

from . import affine, unified_geometry as geometry
from .design import build, compare_shapes
from .hybrid_native import graph_digest, require
from .placement import STOCK

# Deliberately narrow. A shared parameter, a reflected edge distance or an
# angular field needs a different interpretation of "move its X by 2 mm".
KINDS = {
    "hole",
    "boss",
    "rectangle",
    "pocket",
    "slot_x",
    "slot_y",
    "square",
    "counterbore",
    "countersink",
    "bored_boss",
    "recessed_boss",
}
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
NUMBER = r"(?:\d+/[1-9]\d*|\d+(?:\.\d+)?|\.\d+)"
LENGTH = re.compile(rf'([+-]?{NUMBER})\s*(mm|cm|in|inch|inches|")?')
FACTORS = {"mm": 1, "cm": 10, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4}


def length(text):
    match = LENGTH.fullmatch(text)
    require(match, "Expected a length in mm, cm or inches.")
    return float(Fraction(match[1])) * FACTORS[match[2] or "mm"]


def fields(request):
    """Yield (owner, spoken names, field, parameter). Zero literals stay fixed."""
    for key in sorted(STOCK):
        yield "plate", ["plate", "base"], key, key
    seen = set(STOCK)
    counts = {}
    for i, f in enumerate(request["features"], 1):
        kind = f["kind"]
        require(
            kind in KINDS and f["mirror"] == "none" and f["x_from"] == f["y_from"] == "center",
            "Use centered, unmirrored features supported by the plate editor.",
        )
        ordinal = counts.get(kind, 0)
        counts[kind] = ordinal + 1
        nouns = [kind] + (["window"] if kind == "rectangle" else [])
        names = [f"feature {i}", f"f{i}", *nouns]
        if ordinal < len(ORDINALS):
            names.extend(f"{ORDINALS[ordinal]} {noun}" for noun in nouns)
        for field in ("x", "y", *geometry.GEOMETRY_SIZES[kind]):
            key = f[field]
            if key == 0:
                yield f"f{i}", names, field, None
                continue
            require(
                not key.startswith("-") and key not in seen,
                "Give each editable field a separate name and use explicit relations for sharing.",
            )
            seen.add(key)
            yield f"f{i}", names, field, key


def validate(request):
    graph = geometry.compile_graph(request)
    list(fields(request))
    for edit in [{}, *request.get("edits", [])]:
        solid = build(graph, edit or None)[0]
        require(
            compare_shapes(geometry.oracle(request, edit), solid)["ok"],
            "The compiled solid disagrees with the independent construction.",
        )


def clean(text):
    return " ".join(text.lower().replace("−", "-").replace("’", "'").split()).removesuffix(".")


def clean11(text):
    # Qualify pocket depth to keep it distinct from plate depth.
    text = re.sub(r"\b(pocket(?:'s)?) depth\b", r"\1 recess", clean(text))
    # Only a pocket exposes a recess, so the normal field lookup still rejects
    # an incompatible numbered feature. Bare depth continues to mean stock.
    text = re.sub(r"\b((?:feature \d+|f\d+)(?:'s)?) depth\b", r"\1 recess", text)
    text = re.sub(r"\bdepth of (?:the )?(feature \d+|f\d+)\b", r"\1 recess", text)
    return re.sub(
        rf"\bdepth of the ((?:(?:{'|'.join(ORDINALS)}) )?pocket)\b",
        r"recess of the \1",
        text,
    )


def options(request, text, focus):
    text = text.removeprefix("the ")
    if text in ("it", "that", "that dimension"):
        return [focus] if focus else []
    values = affine.expand_parameters(request)
    if text.startswith("parameter "):
        key = text.removeprefix("parameter ")
        return [key] if key in values else []
    entries = list(fields(request))
    last = next((owner for owner, _, _, key in entries if focus and key == focus), None)
    matches = {text} & values.keys()
    for owner, names, field, key in entries:
        forms = {field}
        if owner == last:
            forms.add("its " + field)
        for name in names:
            forms.update([f"{name} {field}", f"{name}'s {field}", f"{field} of the {name}"])
        if text in forms:
            require(
                key is not None, f"'{text}' includes a fixed coordinate. Name an editable field."
            )
            matches.add(key)
    return sorted(matches)


class Choice(Exception):
    def __init__(self, phrase, keys):
        self.phrase, self.keys = phrase, keys


def expression(text, resolve):
    """Parse a linear sum without evaluating source code."""
    text = text.removeprefix("equal to ").removeprefix("match ").removeprefix("the same as ")
    mid = re.fullmatch(r"halfway between (.+?) and (.+?)( (?:plus|minus) .+)?", text)
    if mid:
        text = f"half {mid[1]} plus half {mid[2]}{mid[3] or ''}"
    pieces = re.split(r" (plus|minus|\+|-) ", text)
    terms = []
    offset = 0.0
    for i in range(0, len(pieces), 2):
        sign = -1 if i and pieces[i - 1] in ("minus", "-") else 1
        part = pieces[i]
        if LENGTH.fullmatch(part):
            offset += sign * length(part)
            continue
        factor = 1
        scaled = re.fullmatch(rf"([+-]?{NUMBER}) *(?:times |\* *)(.+)", part)
        if scaled:
            factor, part = float(Fraction(scaled[1])), scaled[2]
        else:
            for word, value in (
                ("half of ", 0.5),
                ("half ", 0.5),
                ("twice ", 2),
                ("double ", 2),
                ("opposite of ", -1),
            ):
                if part.startswith(word):
                    factor, part = value, part[len(word) :]
                    break
        terms.append(dict(source=resolve(part), scale=sign * factor))
    require(terms, "A live link needs at least one source dimension.")
    return (terms[0] if len(terms) == 1 else dict(terms=terms)) | dict(offset=offset)


def draft(original, command, resolve):
    """Construct a tentative graph. Call validate before accepting any change."""
    request = deepcopy(original)
    params = request["parameters"]
    links = request.setdefault("relations", {})
    values = affine.expand_parameters(request)
    # Elliptical corrections still refer to the last accepted target.
    short = re.fullmatch(r"(?:make it|actually,? make it) (.+)", command)
    if short and LENGTH.fullmatch(short[1]):
        command = "set it to " + short[1]
    unlink = re.fullmatch(r"(?:unlink|detach) (.+)", command)
    relative = re.fullmatch(r"(increase|decrease|raise|lower) (.+?) by (.+)", command)
    assign = re.fullmatch(r"(set|change|make|link|tie) (.+?) (?:to|=) (.+)", command)
    if unlink:
        key = resolve(unlink[1])
        require(key in links, f"{key} is already independent.")
        del links[key]
        params[key] = values[key]
    elif relative or assign:
        verb, phrase, rhs = (relative or assign).groups()
        key = resolve(phrase)
        if relative or (verb not in ("link", "tie") and LENGTH.fullmatch(rhs)):
            require(key not in links, f"{key} follows a link. Edit its source or unlink it first.")
            amount = length(rhs)
            if relative:
                require(amount > 0, "Give a positive increment.")
                amount = values[key] + (amount if verb in ("increase", "raise") else -amount)
            params[key] = amount
        else:
            links[key] = expression(rhs, resolve)
            params.pop(key, None)
    else:
        raise ValueError("Use set … to …, increase/decrease … by …, link … to …, unlink … or undo.")
    if not links:
        del request["relations"]
    return request, key


def edit(original, command, resolve):
    request, key = draft(original, command, resolve)
    validate(request)
    return request, key


def start(request):
    validate(request)
    return dict(
        version=10,
        initial=deepcopy(request),
        request=deepcopy(request),
        focus=None,
        pending=None,
        undo=[],
        history=[],
        status="ready",
        reply="Review the dimensions after every change.",
    )


def _apply(state, text):
    command = clean11(text) if state.get("version") == 11 else clean(text)
    require(command and len(text) <= 512, "Use one instruction up to 512 characters.")
    current, focus = state["request"], state["focus"]
    pending = state["pending"]
    if command == "cancel":
        require(pending, "No question is pending.")
        state["pending"] = None
        return "cancelled", "Cancelled the pending instruction."
    if command == "undo":
        require(not pending, "Cancel the pending question before undoing an edit.")
        require(state["undo"], "No earlier edit to undo.")
        old = state["undo"].pop()
        state.update(old)
        return "undone", "Restored the previous design and conversation focus."
    answers = []
    if pending:
        # A bare owner ("the second hole") suffices when it singles out a choice.
        if command in pending["choices"]:
            choices = [command]
        else:
            choices = options(current, command, focus)
            choices.extend(
                key for _, names, _, key in fields(current) if command.removeprefix("the ") in names
            )
        matches = set(choices).intersection(pending["choices"])
        require(len(matches) == 1, "Choose one of " + ", ".join(pending["choices"]) + " or cancel.")
        command = pending["command"]
        answers = [*pending["answers"], matches.pop()]
    remaining = iter(answers)

    def resolve(phrase):
        keys = options(current, phrase, focus)
        require(keys, f"Unknown or fixed field '{phrase}'. Use a parameter name.")
        if len(keys) == 1:
            return keys[0]
        answer = next(remaining, None)
        if answer not in keys:
            raise Choice(phrase, keys)
        return answer

    try:
        request, key = edit(current, command, resolve)
    except Choice as question:
        state["pending"] = dict(command=command, answers=answers, choices=question.keys)
        return "ask", f"Which '{question.phrase}'? Choose " + ", ".join(
            question.keys
        ) + " or cancel."
    state["undo"].append(dict(request=current, focus=focus))
    state.update(request=request, focus=key, pending=None)
    value = affine.expand_parameters(request)[key]
    link = request.get("relations", {}).get(key)
    rule = json.dumps(link, sort_keys=True) if link else "independent"
    return "applied", f"{key} = {value:g} mm ({rule}). Review the resulting design."


def turn(session, text):
    """Return a new session. A failed turn preserves the graph, focus and pending choice."""
    require(isinstance(text, str), "Expected a text instruction.")
    state = deepcopy(session)
    before = affine.expand_parameters(state["request"])
    try:
        status, reply = _apply(state, text)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        state = deepcopy(session)
        status, reply = "refused", str(exc)
    request = state["request"]
    changed = {k: v for k, v in affine.expand_parameters(request).items() if before[k] != v}
    state.update(status=status, reply=reply)
    state["history"].append(
        dict(
            text=text,
            status=status,
            reply=reply,
            changed_mm=changed,
            request_sha256=graph_digest(request),
        )
    )
    return state


def load(path):
    saved = json.loads(Path(path).read_text())
    state = start(saved["initial"])
    for row in saved["history"]:
        state = turn(state, row["text"])
    require(
        state == saved, "Session does not match its replay. Start again from a reviewed request."
    )
    return state


def reviewed(session):
    require(not session["pending"], "Resolve or cancel the pending question before saving.")
    require(
        session["status"] != "refused",
        "Last instruction was refused. Correct it or use an earlier session.",
    )
    return deepcopy(session["request"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "say", "save"):
        p = commands.add_parser(name)
        p.add_argument("source", type=Path)
        if name == "say":
            p.add_argument("text")
        p.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "start":
            state = start(json.loads(args.source.read_text()))
        else:
            state = load(args.source)
        if args.action == "say":
            state = turn(state, args.text)
        data = reviewed(state) if args.action == "save" else state
        content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            out.write(content + "\n")
        if args.action != "save":
            print(state["status"], state["reply"])
            print(
                "Dimensions (mm)",
                json.dumps(affine.expand_parameters(state["request"]), sort_keys=True),
            )
            if state["status"] == "refused":
                raise SystemExit(2)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
