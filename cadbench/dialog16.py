"""Transactional conversations over sectioned plates and tangent supports."""

from copy import deepcopy
import json
import re
from . import affine, curve16, dialog10 as d, gen16
from .hybrid_native import require


def curved(q):
    return q.get("kind") == "arch_support"


def validate(q):
    if curved(q):
        curve16.validate(q)
    else:
        d.validate(q)


def choices(s):
    a = s["current"].get("proposal") or {}
    return [c for c in a.get("suggestions", []) if c["key"] not in a["trace"]["answers"]]


def question(s):
    if s["pending"]:
        return "Which dimension? " + ", ".join(s["pending"]["choices"])
    for c in choices(s):
        if c["required"]:
            hint = f" Suggested {c['suggested']}." if len(c["options"]) > 1 else ""
            return f"{c['key']} — {c['question']} Choose {' or '.join(c['options'])}.{hint}"
    return None


def start(a):
    require(
        a.get("route") in ("curve16", "sections15"),
        "Start with a sectioned plate or curved support.",
    )
    require(gen16.replay(a) == a["request"], "The initial proposal changed.")
    validate(a["request"])
    current = dict(proposal=deepcopy(a), request=deepcopy(a["request"]), focus=None)
    return dict(
        version=16,
        initial=deepcopy(a),
        current=current,
        undo=[],
        redo=[],
        pending=None,
        status="ready",
        reply="Review the dimensions and suggested relationships.",
        history=[],
    )


def names(q, phrase, focus, *, owners=False):
    text = phrase.removeprefix("the ")
    if text in ("it", "that", "that dimension"):
        return [focus] if focus else []
    if curved(q):
        key = curve16.LABELS.get(text)
        return [key] if key in affine.expand_parameters(q) else []
    text = re.sub(r"\brectangular (?:hole|opening)\b", "window", text)
    text = re.sub(r"\b(?:round|circular) hole\b", "hole", text)
    text = (
        re.sub(r"\b(?:circular )?recess(?= |$)", "pocket", text)
        if "depth" in text or owners
        else text
    )
    text = d.clean11(text)
    ids = set(d.options(q, text, focus))
    if owners:
        ids.update(key for _, aliases, _, key in d.fields(q) if text in aliases)
    return sorted(ids)


def accept(s, changes):
    a = s["current"]["proposal"]
    require(a and a["route"] == "sections15", "Use link or unlink after editing dimensions.")
    updated = gen16.answer(a, changes)
    validate(updated["request"])
    return dict(proposal=updated, request=updated["request"], focus=None)


def reply_to_choice(s, text):
    remaining = choices(s)
    require(remaining, "No unanswered choices.")
    c = remaining[0]
    options = c["options"]
    if text in ("yes", "no") and "independent" in options and len(options) == 2 and c["required"]:
        value = next(x for x in options if x != "independent") if text == "yes" else "independent"
    elif text in ("accept", "use suggestion") or (text == "yes" and len(options) == 1):
        value = c["suggested"]
    elif text in ("keep separate", "keep independent", "separate", "independent"):
        value = "independent"
    elif text in options:
        value = text
    else:
        phrase = re.sub(r"^(?:follow|match|use|same as|link to) ", "", text)
        matches = set(names(s["current"]["request"], phrase, None, owners=True)).intersection(
            options
        )
        require(len(matches) == 1, "Choose one of " + ", ".join(options) + ".")
        value = matches.pop()
    require(value in options, "Choose one of " + ", ".join(options) + ".")
    return accept(s, {c["key"]: value})


def change(s, text):
    current = s["current"]
    q = current["request"]
    focus = current["focus"]
    answers = []
    if s["pending"]:
        p = s["pending"]
        keys = names(q, text, focus, owners=True)
        found = set(keys).intersection(p["choices"])
        require(len(found) == 1, "Choose one listed dimension or cancel.")
        answers = p["answers"] + [found.pop()]
        text = p["text"]
    remaining = iter(answers)

    def resolve(phrase):
        keys = names(q, phrase, focus)
        require(keys, f"Unknown dimension '{phrase}'.")
        if len(keys) == 1:
            return keys[0]
        answer = next(remaining, None)
        if answer not in keys:
            raise d.Choice(phrase, keys)
        return answer

    # A compound turn validates only the final solid so coupled changes can cross
    # an invalid intermediate state. No partial graph or focus is ever committed.
    commands = re.split(
        r"\s*;\s*| and (?=(?:set|change|increase|decrease|link|unlink|detach|make) )", text
    )
    require(1 <= len(commands) <= 8, "Use up to eight edits in one turn.")
    for command in commands:
        if curved(q) and (
            m := re.fullmatch(
                r"(?:use|make) (?:a )?flat bridge with (?:shoulder )?radius (.+)", command
            )
        ):
            require(
                "radius" not in affine.expand_parameters(q), "Edit the existing radius by name."
            )
            q = deepcopy(q)
            q["parameters"]["radius"] = d.length(m[1])
            focus = "radius"
            continue
        if curved(q) and command in ("use a semicircle", "use a semicircular crown"):
            require(
                "radius" in q["parameters"],
                "Use an independent shoulder radius before removing it.",
            )
            q = deepcopy(q)
            del q["parameters"]["radius"]
            affine.plan(q)
            focus = None
            continue
        if m := re.fullmatch(r"keep (.+?) (?:equal to|aligned with|linked to) (.+)", command):
            command = f"link {m[1]} to {m[2]}"
        if m := re.fullmatch(r"move (.+?) (right|left|up|down) by (.+)", command):
            owner, direction, amount = m.groups()
            require(not curved(q), "Edit the arch span or rise by name.")
            verb = "increase" if direction in ("right", "up") else "decrease"
            axis = "x" if direction in ("right", "left") else "y"
            command = f"{verb} {owner} {axis} by {amount}"
        if m := re.fullmatch(r"(?:now |actually,? )?(?:increase|decrease) by (.+)", command):
            command = ("decrease" if "decrease" in command else "increase") + " it by " + m[1]
        try:
            q, focus = d.draft(q, command, resolve)
            affine.plan(q)
        except d.Choice as e:
            s["pending"] = dict(text=text, answers=answers, choices=e.keys)
            return None
    validate(q)
    return dict(proposal=None, request=q, focus=focus)


def apply(s, text):
    command = d.clean(text)
    require(command and len(text) <= 1024, "Give a short edit or answer.")
    if command == "cancel":
        require(s["pending"], "There is no unfinished edit.")
        s["pending"] = None
        return "cancelled", "Discarded the unfinished edit."
    if command in ("undo", "redo"):
        require(not s["pending"], "Cancel or finish the open edit first.")
        stack = s[command]
        require(stack, "Nothing to " + command + ".")
        s["redo" if command == "undo" else "undo"].append(s["current"])
        s["current"] = stack.pop()
        return command, "Restored the design and its conversation context."
    if s["pending"]:
        updated = change(s, command)
    elif command.startswith("answer "):
        values = json.loads(text.strip()[7:])
        updated = accept(s, values)
    elif command == "apply suggestions":
        a = s["current"]["proposal"]
        require(a is not None, "Suggestions apply before free editing.")
        values = gen16.suggestions(a)
        require(values, "No multi-option suggestions remain.")
        updated = accept(s, values)
    elif question(s) or command.startswith("choose "):
        updated = reply_to_choice(s, command.removeprefix("choose "))
    else:
        updated = change(s, command)
    if updated is None:
        return "ask", "The proposed edit needs a more specific target."
    s["undo"].append(s["current"])
    s.update(current=updated, redo=[], pending=None)
    return "applied", "Validated the updated geometry."


def turn(session, text):
    require(isinstance(text, str), "Use a text turn.")
    s = deepcopy(session)
    before = affine.expand_parameters(s["current"]["request"])
    try:
        status, reply = apply(s, text)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        s = deepcopy(session)
        status, reply = "refused", str(exc)
    after = affine.expand_parameters(s["current"]["request"])
    changed = {k: v for k, v in after.items() if before.get(k) != v}
    s.update(status=status, reply=reply)
    s["history"].append(
        dict(
            text=text,
            status=status,
            changed_mm=changed,
            removed=sorted(before.keys() - after.keys()),
        )
    )
    return s


def replay(saved):
    s = start(saved["initial"])
    for item in saved["history"]:
        s = turn(s, item["text"])
    require(s == saved, "Conversation differs from replay.")
    return s


def reviewed(s):
    require(not question(s), "Resolve the outstanding question before export.")
    require(s["status"] != "refused", "Correct the refused turn or return to a previous session.")
    return deepcopy(s["current"]["request"])
