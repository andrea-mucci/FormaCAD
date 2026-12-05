"""Read bounded, line-oriented plate specifications without losing source offsets."""

import re
from .hybrid_native import require

STOCK = re.compile(
    r"(?:(?:make|design|create|build) )?(?:an? )?(?:rectangular )?(?:plate|base plate|stock)", re.I
)
HEADER = re.compile(r"(?:add|make|create|cut|place|include|form|machine) (?:an? |the )?(.+)", re.I)
POSITION = re.compile(
    r"(?:(?:one|first|the first) (?:hole|opening|recess|pocket|boss|slot|window|feature) (?:is )?)?"
    r"(?:(?:positioned|located|measured|coordinates|position|offsets?) )?"
    r"(?:relative to|from) (?:the )?(?:(?:plate )?cent(?:er|re)(?: of (?:the )?plate)?)",
    re.I,
)
OTHER = re.compile(
    r"(?:the )?(?:other|second|next|first|one)(?: (?:hole|opening|recess|pocket|boss|slot|window|feature))?",
    re.I,
)
FIELD = re.compile(r"(width|length|depth|thickness|diameter|height|x|y)\s*[:=]\s*(.+)", re.I)
NUMBER = re.compile(r"([+−-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(mm|cm|millimet(?:er|re)s?)\.?", re.I)
BAD = re.compile(
    r"\b(?:not|no|except|without|instead|minus|plus|twice|half|opposite|different|unless|offset|larger|smaller|above|below|left|right|or|independent|unlinked|fixed|mirror|fillet|chamfer|threaded|countersunk|counterbored|counterbore|tapered|hexagonal|triangular|oval|elliptical|curved|angled|rounded corners|deeper|shallower|double|triple|less|more|except|than|between|plus|minus|and)\b",
    re.I,
)
FIELDS = dict(
    boss={"diameter", "height"},
    hole={"diameter"},
    pocket={"diameter", "recess"},
    rectangle={"length", "width"},
    slot_x={"length", "width"},
    slot_y={"length", "width"},
)
ORDINAL = "first second third fourth fifth sixth seventh eighth".split()


def eligible(prompt):
    if not isinstance(prompt, str):
        return False
    lines = prompt.strip().splitlines()
    return bool(
        lines
        and STOCK.fullmatch(lines[0].strip().rstrip(":."))
        and any(FIELD.fullmatch(line.strip().lstrip("*-• ").strip()) for line in lines[1:])
    )


def read(prompt):
    require(
        eligible(prompt) and len(prompt) <= 6000,
        "Use a plate heading and labelled dimension lines.",
    )
    blocks = [dict(heading="plate", parts=[{}])]
    offset = 0
    for raw in prompt.splitlines(keepends=True):
        start = offset
        offset += len(raw)
        line = raw.strip().lstrip("*• ").strip()
        if line.startswith("- "):
            line = line[2:].strip()
        if not line:
            continue
        title = line.rstrip(":.").strip()
        b = blocks[-1]
        if not b["parts"][0] and len(blocks) == 1 and STOCK.fullmatch(title):
            continue
        if m := HEADER.fullmatch(title):
            heading = m[1].lower()
            require(
                not BAD.search(heading)
                and re.fullmatch(r"(?:2 )?[a-z ()-]+", heading)
                and len(heading) <= 100,
                "Use one supported feature name per heading.",
            )
            blocks.append(dict(heading=heading, parts=[{}]))
            continue
        if POSITION.fullmatch(title):
            require(len(blocks) > 1, "Give a feature before its center position.")
            continue
        if OTHER.fullmatch(title):
            require(len(blocks) > 1, "Specify the grouped operation first.")
            if {"x", "y"} <= b["parts"][-1].keys():
                b["parts"].append({})
            continue
        m = FIELD.fullmatch(line)
        require(
            m is not None, "Unrecognized specification line. Use a heading or a labelled dimension."
        )
        key = m[1].lower()
        if len(blocks) == 1 and key == "length":
            key = "depth"
        elif len(blocks) > 1 and key == "depth":
            key = "recess"
        part = b["parts"][-1]
        if key in ("x", "y") and {"x", "y"} <= part.keys():
            part = {}
            b["parts"].append(part)
        require(key not in part, "Duplicate field. Give each feature a single value per dimension.")
        text = m[2]
        pos = start + raw.index(line) + m.start(2)
        item = dict(text=text, span=[pos, pos + len(text)])
        if n := NUMBER.fullmatch(text):
            item["mm"] = float(n[1].replace("−", "-")) * (10 if n[2].lower() == "cm" else 1)
        else:
            require(
                len(blocks) > 1
                and len(text) <= 160
                and not BAD.search(text)
                and re.fullmatch(r"[a-zA-Z0-9 ’'._-]+", text)
                and re.search(
                    r"\b(same|match(?:es)?|equal|aligned|follow(?:s)?|link(?:ed)?|tracks?|copy)\b",
                    text,
                    re.I,
                ),
                "Give an explicit metric dimension or a direct same-field reference.",
            )
        part[key] = item
    require(
        set(blocks[0]["parts"][0]) == {"width", "depth", "thickness"}
        and len(blocks[0]["parts"]) == 1,
        "Specify plate width, depth (or length) and thickness.",
    )
    require(1 <= len(blocks) - 1 <= 8, "Supply one to eight feature headings.")
    return blocks[0]["parts"][0], blocks[1:]


def family(text):
    """Restrict clearly named families. The network still ranks compatible sources."""
    t = text.lower()
    if re.search(r"\b(slots?|obrounds?)\b", t):
        return {"slot_x", "slot_y"}
    if re.search(r"\b(rectang\w*|windows?)\b", t):
        return {"rectangle"}
    if re.search(r"\b(boss(?:es)?|raised|protrusions?|pads?|posts?)\b", t):
        return {"boss"}
    if re.search(r"\b(recess(?:es)?|pockets?|blind)\b", t):
        return {"pocket"}
    if re.search(r"\b(?:round|circular) (?:holes?|openings?)\b", t):
        return {"hole"}
    if re.search(r"\b(holes?|bores?)\b", t):
        return {"hole"}
    return set(FIELDS)


def sources(phrase, field, features):
    """Return all field-compatible indices and those allowed by explicit language."""
    t = phrase.lower()
    all_ids = [i for i, f in enumerate(features) if field in f]
    ids = [i for i in all_ids if features[i]["kind"] in family(t)]
    if m := re.search(r"\b(?:feature\s*|f)(\d+)\b", t):
        require(not re.search(r"\d", t[: m.start()] + t[m.end() :]), "Name just one source.")
        ids = [i for i in ids if i == int(m[1]) - 1]
    else:
        require(not re.search(r"\d", t), "Use a direct reference without arithmetic.")
    roles = set(re.findall(r"\b(x|y|width|length|diameter|height|depth|thickness)\b", t))
    allowed = {field, "depth" if field == "recess" else field}
    if field == "y":
        allowed.add("height")
    require(roles <= allowed, "Use a reference to the same dimension.")
    ords = [i for i, w in enumerate(ORDINAL) if re.search(r"\b" + w + r"\b", t)]
    require(len(ords) <= 1, "Name one reference source.")
    if ords:
        if re.search(r"\bfeature\b", t) and family(t) == set(FIELDS):
            ids = [i for i in ids if i == ords[0]]
        else:
            ids = ids[ords[0] : ords[0] + 1]
    elif re.search(r"\b(previous|last|preceding|latest)\b", t):
        ids = ids[-1:]
    require(ids, "Name an earlier feature with a compatible dimension.")
    return all_ids, ids
