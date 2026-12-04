"""Replayable contextual numeric edits with deterministic graph and solid checks."""

import json
from pathlib import Path
import re

from . import dialog10 as d, edit11
from .hybrid_native import require


def start(request):
    return d.start(request) | dict(version=11)


def explicit(state, text):
    """A rejected explicit numeric edit must not be rescued by changing its meaning."""
    command = d.clean11(text)
    if re.match(r"(?:link|tie|unlink|detach) |(?:set|make|change) parameter ", command):
        return True
    match = re.fullmatch(
        r"(?:set|make|change|increase|decrease|raise|lower) (.+?) (?:to|by|=) (.+)", command
    )
    if not match or not d.LENGTH.fullmatch(match[2]):
        return False
    try:
        return bool(d.options(state["request"], match[1], state["focus"]))
    except ValueError:
        return True


def turn(session, text):
    require(session.get("version") == 11, "Start a Gen-11 conversation from a reviewed request.")
    result = d.turn(session, text)
    route, command, trace = "grammar", text, {}
    if (
        result["status"] == "refused"
        and not session["pending"]
        and not explicit(session, text)
        and len(text) <= 512
    ):
        try:
            command, trace = edit11.predict(session, text)
        except ValueError as exc:
            trace = {"declined": str(exc)}
            result["reply"] += " " + str(exc)
        else:
            route = "neural"
            result = d.turn(session, command)
            result["reply"] = f"Interpreted as “{command}”. " + result["reply"]
    result["history"][-1].update(
        text=text, route=route, command=command, trace=trace, reply=result["reply"]
    )
    return result


def load(path):
    saved = json.loads(Path(path).read_text())
    state = start(saved["initial"])
    for row in saved["history"]:
        state = turn(state, row["text"])
    require(state == saved, "Session differs from replay. Start again from a reviewed request.")
    return state


reviewed = d.reviewed
