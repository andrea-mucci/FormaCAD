"""Preserve separate row and column instructions before advanced neural assignment."""

import re
from . import advanced14, dialog10, draft13
from .hybrid_native import require

COUNTS = {
    name: str(n)
    for n, name in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
    )
}
LENGTH = rf'{dialog10.NUMBER}\s*(?:mm|cm|inches|inch|in|")?'
TRIGGER = re.compile(r"\b(?:rows?|columns?)\s+(?:spaced|separated|at|with spacing)\b", re.I)
AXIS = re.compile(
    rf"([a-z]+|\d+) (columns|rows) (?:spaced|separated by|at|with spacing) ({LENGTH})(?: apart)?"
)
EDGE = rf"({LENGTH}) from (?:the )?(left|right|bottom|top)(?: edge)?"
PLACED = re.compile(
    rf"(put|place|add|make|drill|cut) (?:a |an )?([a-z ]+?) {EDGE} and {EDGE},? with (.+)"
)
CENTER = re.compile(
    rf"(drill|cut|place|add|make|put) (?:a |an )?({LENGTH}) (hole|through hole) at (?:the )?(?:centre|center)"
)


def normalize(text):
    first, *lines = draft13.clauses(text)
    out = []
    for line in lines:
        if TRIGGER.search(line):
            require(out, "Describe the feature before giving its pattern.")
            axes = re.sub(r"^(?:make|use|create|arrange in|repeat in) ", "", line)
            for clause in re.split(r",? and |, ", axes):
                match = AXIS.fullmatch(clause)
                require(match, "Give each row or column count and spacing separately.")
                count, axis, pitch = match.groups()
                count = COUNTS.get(count, count)
                require(count.isdigit(), "Give an integer pattern count.")
                out[-1] += f", {count} {axis}, {axis[:-1]} spacing {pitch}"
        elif m := PLACED.fullmatch(line):
            verb, name, a, edge_a, b, edge_b, sizes = m.groups()
            verb = "place" if verb == "put" else verb
            out.append(f"{verb} a {name}, {a} from {edge_a}, {b} from {edge_b}, {sizes}")
        elif m := CENTER.fullmatch(line):
            verb, size, name = m.groups()
            verb = "place" if verb == "put" else verb
            out.append(f"{verb} a {name}, diameter {size}, x 0, y 0")
        else:
            out.append(line)
    normalized = ". ".join([first, *out]) + "."
    require(
        advanced14.eligible(normalized),
        "Restate the pattern with comma-separated counts, pitches and edge distances.",
    )
    return normalized


def predict(text):
    normalized = normalize(text)
    a = advanced14.predict(normalized)
    a["trace"]["original_pattern"] = text
    a["source"] += " after explicit pattern normalization"
    a["warnings"].insert(
        0,
        "The row or column instruction applies to the preceding operation. Review this interpretation · "
        + normalized,
    )
    return a
