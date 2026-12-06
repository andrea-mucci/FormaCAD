"""Replay partial plate descriptions. Only explicit answers can fill missing dimensions."""

import re
from . import affine, dialog10, search4
from .hybrid_native import require
from .unified_geometry import GEOMETRY_SIZES

SIZE = r"(?:\?|[+-]?(?:\d+/[1-9]\d*|\d+(?:\.\d+)?|\.\d+))"
VALUE = rf'(?:{SIZE}(?:\s*(?:mm|cm|inches|inch|in|"))?|(?:same as|opposite of) feature (?:\d+|\?))'
PLATE = re.compile(
    rf"(?:make (?:a )?)?plate ({SIZE}) *(?:x|by) *({SIZE}) *(?:x|by) *({SIZE})(?: *(mm|cm|inches|inch|in))?"
)
PAIR = re.compile(rf" at *\(({VALUE}), *({VALUE})\)")
FIELD = re.compile(rf"(?:,? +(?:and |with )?)([a-z]+) *(?:=|of |is )?({VALUE})(?=,| |$)")
REPEAT = re.compile(rf" repeat (\d+) along ([xy]) (?:at |with )?pitch ({VALUE})$")
ALIASES = {
    "horizontal slot": "slot_x",
    "vertical slot": "slot_y",
    "window": "rectangle",
    "bored boss": "bored_boss",
    "recessed boss": "recessed_boss",
    "counterbored hole": "counterbore",
    "countersunk hole": "countersink",
}
NAMES = {k: k for k in dialog10.KINDS} | ALIASES


def clauses(prompt):
    require(
        isinstance(prompt, str) and 0 < len(prompt) <= 6000, "Supply a short plate description."
    )
    return re.split(r"\. +| *; *", dialog10.clean(prompt.replace("×", "x")))


def dedicated(prompt):
    first, *lines = clauses(prompt)
    if not PLATE.fullmatch(first) or not lines:
        return False
    try:
        parse_rows(lines)
    except ValueError:
        # Never let an unparsed repeat instruction disappear in a simpler reader.
        require(
            not any(re.search(r"\brepeat \d+ along [xy]\b", line) for line in lines),
            "Check the pattern syntax and specify each field once.",
        )
        return False
    return True


def feature(line):
    line = re.sub(r"^(?:add|cut|place|make|drill) (?:a |an )?", "", line)
    axes = {}
    while m := REPEAT.search(line):
        count, axis, pitch = m.groups()
        require(
            axis not in axes and 2 <= int(count) <= 16,
            "Repeat each axis once, with 2 to 16 instances including the first.",
        )
        axes[axis] = (int(count), pitch)
        line = line[: m.start()]
    name = next(
        (k for k in sorted(NAMES, key=len, reverse=True) if line == k or line.startswith(k + " ")),
        None,
    )
    require(name, "Name a supported plate feature.")
    kind = NAMES[name]
    values = {}
    tail = line[len(name) :]
    if re.search(r" (?:x|y|diameter|dia|width|length|height|depth|recess|mouth|bore|side)$", tail):
        tail += " ?"
    elif re.search(r" (?:same as|opposite of) feature$", tail):
        tail += " ?"
    while tail:
        if m := PAIR.match(tail):
            items = zip("xy", m.groups())
        else:
            m = FIELD.match(tail)
            require(m, "Cannot interpret feature text near " + tail[:80])
            key, value = m.groups()
            items = [({"depth": "recess", "dia": "diameter"}.get(key, key), value)]
        for k, v in items:
            require(
                k in ("x", "y", *GEOMETRY_SIZES[kind]) and k not in values,
                "Unexpected or repeated dimension " + k,
            )
            values[k] = v
        tail = tail[m.end() :]
    return kind, values, axes


def parse_rows(lines):
    # Resolve deferred assignments by expanded feature number. A copy already
    # has driven fields, so only the first member can receive an assignment.
    rows = {}
    index = 1
    for line in lines:
        deferred = re.fullmatch(r"set feature (\d+) (.+)", line)
        if deferred:
            n = int(deferred[1])
            require(n in rows, "Set a previously described source feature.")
            kind, values, _ = rows[n]
            field = FIELD.fullmatch(" " + deferred[2])
            require(field, "Give one named dimension per assignment.")
            key = {"depth": "recess", "dia": "diameter"}.get(field[1], field[1])
            require(
                key in ("x", "y", *GEOMETRY_SIZES[kind]) and key not in values,
                "Unknown or repeated assignment.",
            )
            values[key] = field[2]
        else:
            rows[index] = feature(line)
            axes = rows[index][2]
            index += axes.get("x", (1,))[0] * axes.get("y", (1,))[0]
            require(index <= 17, "At most 16 expanded features.")
    return rows


def rebuild(prompt, answers=()):
    """Reconstruct every slot from source. No serialized geometry is trusted."""
    first, *lines = clauses(prompt)
    stock = PLATE.fullmatch(first)
    require(
        stock and lines,
        "Start with Plate WIDTH x DEPTH x THICKNESS mm. Add one feature per sentence.",
    )
    require(isinstance(answers, (list, tuple)) and len(answers) <= 64, "Invalid answer list.")
    p, links, features, missing = {}, {}, [], []
    questions = []
    alternatives = {}
    rows = parse_rows(lines)
    cursor = 0

    def slot(key, field, raw, unit=""):
        nonlocal cursor
        if raw.endswith("feature ?"):
            prefix = raw[:-1]
            if cursor == len(answers):
                missing.append(key)
                questions.append(
                    f"Which earlier feature supplies {key} ({prefix.strip()})? Give its number."
                )
                return
            answer = answers[cursor]
            require(isinstance(answer, str) and len(answer) <= 100, "Give a feature number.")
            number = re.fullmatch(r"(?:feature )?(\d+)", dialog10.clean(answer))
            require(number, "Give an earlier feature number to preserve the requested link.")
            raw = prefix + number[1]
            cursor += 1
        if raw.startswith("?"):
            unit = raw[1:].strip() or unit or "mm"
            if cursor == len(answers):
                missing.append(key)
                label = key.replace("_", " ")
                if "_" in key:
                    label = "feature " + label[1:]
                guide = f"Give a length (default {unit})."
                alternatives[key] = [i for i, f in enumerate(features, 1) if field in f]
                if alternatives[key]:
                    n = next(i for i, f in enumerate(features, 1) if field in f)
                    guide += f" To keep it linked, say 'same as feature {n}'."
                questions.append(f"What is the {label}? {guide}")
                return
            answer = answers[cursor]
            require(
                isinstance(answer, str) and 0 < len(answer) <= 100,
                "Give a short length or reference.",
            )
            raw = re.sub(r"^(?:use |make it |it is )", "", dialog10.clean(answer))
            if not re.fullmatch(rf"[+-]?{dialog10.NUMBER}", raw):
                unit = ""
            cursor += 1
        link = re.fullmatch(r"(same as|opposite of) feature (\d+)", raw)
        if link:
            n = int(link[2])
            require(
                1 <= n <= len(features)
                and field in ("x", "y", *GEOMETRY_SIZES[features[n - 1]["kind"]]),
                "Reference an earlier feature with this dimension.",
            )
            require(
                link[1] == "same as" or field in ("x", "y"), "Only coordinates can be opposite."
            )
            links[key] = dict(
                source=features[n - 1][field], scale=1 if link[1] == "same as" else -1, offset=0
            )
        else:
            value = dialog10.length(raw + unit)
            require(
                abs(value) <= 1000 and (field in ("x", "y") or value > 0),
                "Use a positive size or a signed coordinate within ±1000 mm.",
            )
            p[key] = value

    for key, v in zip(("width", "depth", "thickness"), stock.groups()[:3]):
        slot(key, key, v, stock[4] or "")
    for kind, values, axes in rows.values():
        prefix = f"f{len(features) + 1}_"
        fields = ("x", "y", *GEOMETRY_SIZES[kind])
        for k in fields:
            slot(prefix + k, k, values.get(k, "?"))
        for axis in sorted(axes):
            slot(prefix + "pitch_" + axis, "pitch", axes[axis][1])
        for j in range(axes.get("y", (1,))[0]):
            for i in range(axes.get("x", (1,))[0]):
                require(len(features) < 16, "At most 16 expanded features.")
                f = dict(kind=kind, mirror="none", x_from="center", y_from="center")
                for k in fields:
                    key = f[k] = f"f{len(features) + 1}_{k}"
                    if i or j:
                        shift = {"x": i, "y": j}.get(k, 0)
                        base = dict(source=prefix + k, scale=1)
                        links[key] = (
                            dict(
                                terms=[base, dict(source=prefix + "pitch_" + k, scale=shift)],
                                offset=0,
                            )
                            if shift
                            else dict(**base, offset=0)
                        )
                features.append(f)
    require(cursor == len(answers), "Unexpected answer after the final dimension.")
    require(
        len(missing) + len(p) + len(links) <= 64, "At most 64 dimensions including pattern copies."
    )
    q = dict(parameters=p, features=features, edits=[])
    if links:
        q["relations"] = links
    trace = dict(prompt=prompt, answers=list(answers))
    if missing:
        return dict(
            trace=trace,
            missing=missing,
            question=questions[0],
            possible_sources=alternatives.get(missing[0], []),
        )
    affine.expand_parameters(q)
    try:
        dialog10.validate(q)
    except (RuntimeError, ArithmeticError) as exc:
        raise ValueError(f"Geometry check failed. {exc}") from exc
    return dict(trace=trace, missing=[], request=q)


def turn(state, text):
    t = state["trace"]
    answers = t["answers"]
    if text.strip().lower() == "undo":
        require(answers, "There is no answer to undo.")
        return rebuild(t["prompt"], answers[:-1])
    require(state["missing"], "All dimensions supplied.")
    bare = dialog10.clean(text)
    if re.fullmatch(r"[0-9]{1,3}", bare) and int(bare) in state["possible_sources"]:
        raise AmbiguousNumber(
            f"Does {bare} mean a length or feature {bare}? Include a unit for a fixed length, or say 'same as feature {bare}' for a live link."
        )
    return rebuild(t["prompt"], [*answers, text])


class AmbiguousNumber(ValueError):
    """A bare number could select a compatible source or specify a length."""


def proposal(state):
    s = rebuild(**state["trace"])
    require(not s["missing"], s.get("question", "Incomplete plate."))
    t = s["trace"]
    answers = []
    for i, answer in enumerate(t["answers"]):
        field = rebuild(t["prompt"], t["answers"][:i])["missing"][0]
        answers.append(f"{field} = {answer}")
    item = dict(
        route="draft13",
        source="Explicit dimensions and pattern dependencies",
        trace=s["trace"],
        request=s["request"],
        bindings=[],
        questions=[],
        warnings=[
            *answers,
            "Coordinates are measured from the plate centre. Pattern counts include the first feature. Check the live links.",
        ],
        reading=None,
        mode="gen13",
    )
    result = search4.select([item], 1, [], s["trace"]["prompt"])
    for a in [result, *result["candidates"]]:
        a["mode"] = "gen13"
    return result
