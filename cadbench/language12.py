"""A fully consumed prose grammar for explicit plate descriptions.

This route is deliberately labelled symbolic. Each phrase contributes named
arguments, including both members of coordinate pairs and grouped references.
The ordinary compiler enforces completeness, type compatibility and direction.
"""

import re

from . import whole7
from .hybrid_native import require

LIMIT = 8
N = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
V = rf"(?:{N}|zero)"
U = r"(?:\s*mm\b)?"
NOUN = r"(?:hole|bore|boss|pocket|window|opening)"
FIELD = r"(?:diameter|dia|height|depth|length|width|x|y)"
ORD = "first second third fourth fifth sixth seventh eighth".split()
REF = rf"(?:feature\s+[1-8]|(?:(?:{'|'.join(ORD)}|previous|last)\s+)?{NOUN})"
FIELDS = rf"{FIELD}(?:(?:,\s*(?:and\s+)?|\s+and\s+){FIELD})*"
KIND = dict(bore="hole", opening="rectangle", window="rectangle")
ROLE = dict(
    depth="recess",
    dia="diameter",
    across="diameter",
    high="height",
    tall="height",
    deep="recess",
    long="length",
    wide="width",
)
ASK = "Give each feature a distinct sentence and name the earlier source of every relationship."


# Reject incompatible operation words before another reader can drop them.
# This is a narrow consistency check for the four long-program feature types.
_MOD = rf"(?:(?:a|an|the|another|round|circular|cylindrical|rectangular|through|{N}|mm)[ -]+)*"
CONFLICT = re.compile(
    rf"\b(?:(?:through|cut|drill|bore out)[ -]+{_MOD}(?:boss|post)"
    rf"|through[ -]+{_MOD}pocket|pocket[ -]+(?:all the way )?through"
    rf"|(?:raise|extrude upwards)[ -]+{_MOD}(?:hole|bore|window|opening|pocket)"
    rf"|blind[ -]+{_MOD}(?:hole|bore|window|opening)"
    rf"|rectangular[ -]+{_MOD}(?:hole|boss|post|pocket)"
    rf"|(?:round|circular|cylindrical)[ -]+{_MOD}(?:window|opening)"
    rf"|(?:skip|omit|remove|ignore|exclude|without|no|not)[ -]+{_MOD}(?:{NOUN}|post|feature))\b",
    re.I,
)


def check_intent(text):
    require(
        not CONFLICT.search(" ".join(text.split())),
        "Conflicting feature instructions. Specify through holes or windows, recessed pockets and raised bosses explicitly.",
    )


def resolve(ref, ops):
    parts = ref.split()
    if parts[0] == "feature":
        i = int(parts[1])
        require(0 < i < len(ops), ASK)
        return i
    matches = [i for i, op in enumerate(ops) if op == KIND.get(parts[-1], parts[-1])]
    if len(parts) == 1:
        require(len(matches) == 1, ASK)
        return matches[0]
    pos = -1 if parts[0] in ("last", "previous") else ORD.index(parts[0])
    require(bool(matches) and pos < len(matches), ASK)
    return matches[pos]


HEADER = re.compile(
    rf"(?:(?:please )?(?:make|use|start with|i need|create) (?:a )?)?(?:plate|slab) (?:measuring )?({N}){U}\s*x\s*({N}){U}\s*x\s*({N})\s*mm\b"
)
FEATURE = re.compile(
    rf"(?:then |next |for )?(?:(?:start with|finish with|i need|put|place|raise|add|drill|cut|center|make|create) )?"
    rf"(?:(?:a|an|another|the|the final) )?(?:({V}){U} )?"
    rf"(?:(round|circular|rectangular|cylindrical|through) )?({NOUN})\b"
)
# Each alternative consumes a complete phrase. More specific forms precede
# shorter ones, so a grouped reference can never silently lose a field.
RULES = [
    ("contrast", rf"(?:the )?opposite ([xy]) and (?:the )?same ({FIELDS}) as (?:the )?({REF})"),
    ("pair", rf"\(\s*({V}){U}\s*,\s*({V}){U}\s*\){U}"),
    ("number", rf"({FIELD})\s*(?:(?:is|of|to|=)\s*)?({V}){U}"),
    ("suffix", rf"({V}){U} (across|high|tall|deep|long|wide|in diameter)"),
    ("group", rf"(?:copy|match|use|take) (?:the )?({FIELDS}) (?:of|from) (?:the )?({REF})"),
    ("follow", rf"(?:have it )?(?:follow|match) (?:the )?({REF}) for (?:its )?({FIELDS})"),
    ("group", rf"(?:the )?(?:same )?({FIELDS}) (?:as|from|of) (?:the )?({REF})"),
    ("mirror", rf"(?:mirror|reverse|negate) (?:its |the )?([xy]) (?:from|of) (?:the )?({REF})"),
    ("reverse_axis", rf"opposite (?:the )?({REF}) in ([xy])"),
    ("level", rf"keep(?:ing)? it level with (?:the )?({REF}) in ([xy])"),
    (
        "signed",
        rf"(?:its )?({FIELD}) (?:is |should )?(opposite of|opposite|negative of|same as|linked to|tied to|track|tracks|matches|following|follows) (?:the )?({REF})",
    ),
    (
        "source_first",
        rf"(?:that follows|keep|copy|follow|following|matching|match) (?:the )?({REF}) ({FIELD})",
    ),
    ("source_first", rf"the ({REF}) ({FIELD})"),
    ("same_owner", r"(?:mirror|negate|reverse) its ([xy])"),
    ("opposite", rf"(?:the )?opposite ([xy]) (?:of|from) (?:the )?({REF})"),
]
RULES = [(name, re.compile(pattern + r"(?=$|[ ,;])")) for name, pattern in RULES]
JOIN = re.compile(
    r"(?:(?:[,;]|\s)+|(?:with|and|but|at|on|is|give it|located at|centered at|centred at) )+"
)
SPLIT = re.compile(
    r"(?<!\d)\.(?!\d)|\.(?=\s|$)|,\s*(?=then )|;\s*(?=(?:then |next )?(?:add|drill|cut|put|place|raise|make|create)\b)"
)


def parse(text):
    require(isinstance(text, str) and 0 < len(text) <= 6000, ASK)
    check_intent(text)
    clean = " ".join(
        text.lower().replace("×", "x").replace("−", "-").replace("ø", "diameter ").split()
    )
    sentences = [s.strip() for s in SPLIT.split(clean) if s.strip()]
    require(bool(sentences), ASK)
    stock = HEADER.fullmatch(sentences[0])
    require(stock, ASK)
    ops = ["plate"]
    args = []
    evidence = []
    owner = 0

    def put(field, value=None, src=None, negative=False):
        field = ROLE.get(field, field) if owner else field
        require(field in whole7.FIELDS[ops[owner]], ASK)
        if src is None:
            link = "copy"
            value = ["0" if value == "zero" else value, "mm"]
        else:
            require(0 < src < owner, ASK)
            link = ("opposite" if negative else "same") + str(src)
        args.append(dict(owner=owner, field=field, link=link, value=value))

    for k, v in zip(whole7.FIELDS["plate"], stock.groups(), strict=True):
        put(k, v)
    for sentence in sentences[1:]:
        start = len(args)
        delayed = re.match(r"(?:set|link|give) feature ([1-8]) ", sentence)
        # Move a leading X coordinate behind the introduction it modifies.
        front = re.fullmatch(rf"(at x {V}{U}) (.+)", sentence)
        phrase = sentence
        if front and (intro := FEATURE.match(front[2])):
            phrase = intro[0] + " " + front[1] + front[2][intro.end() :]
        feature = FEATURE.match(phrase)
        if delayed:
            owner = int(delayed[1])
            require(owner < len(ops), ASK)
            rest = sentence[delayed.end() :]
            if sentence.startswith("link "):
                rest = rest.replace(" to ", " linked to ", 1)
        elif feature:
            size, shape, noun = feature.groups()
            owner = len(ops)
            require(owner <= LIMIT, ASK)
            kind = KIND.get(noun, noun)
            if shape == "through":
                require(kind in ("rectangle", "hole"), ASK)
            elif shape:
                require((shape == "rectangular") == (kind == "rectangle"), ASK)
            ops.append(kind)
            if size:
                put("diameter", size)
            rest = phrase[feature.end() :]
        else:
            require(owner > 0, ASK)
            rest = sentence
        last_source = None
        while rest:
            if join := JOIN.match(rest):
                rest = rest[join.end() :]
            for name, pattern in RULES:
                m = pattern.match(rest)
                if m:
                    break
            else:
                raise ValueError(ASK)
            rest = rest[m.end() :]
            if name == "pair":
                put("x", m[1])
                put("y", m[2])
            elif name == "number":
                put(m[1], m[2])
            elif name == "suffix":
                put("diameter" if m[2] == "in diameter" else m[2], m[1])
            elif name == "same_owner":
                require(last_source is not None, ASK)
                put(m[1], src=last_source, negative=True)
            else:
                if name == "contrast":
                    last_source = resolve(m[3], ops[:owner])
                    put(m[1], src=last_source, negative=True)
                    for field in re.findall(rf"\b{FIELD}\b", m[2]):
                        put(field, src=last_source)
                    continue
                if name in ("source_first", "follow", "level", "reverse_axis"):
                    ref, fields = m.groups()
                else:
                    fields, ref = m[1], m.groups()[-1]
                last_source = resolve(ref, ops[:owner])
                negative = name in ("mirror", "opposite", "reverse_axis") or (
                    name == "signed" and m[2].startswith(("opposite", "negative"))
                )
                for field in re.findall(rf"\b{FIELD}\b", fields):
                    put(field, src=last_source, negative=negative)
        require(len(args) > start, ASK)
        evidence.append(dict(phrase=sentence, owner=owner, arguments=args[start:]))
    require(5 <= len(ops) <= LIMIT + 1, ASK)
    trace = dict(operations=ops, arguments=args, phrases=evidence, interpreted_text=text)
    return whole7.lower(trace, max_features=LIMIT) | dict(
        route="explicit12", source="Explicit prose grammar"
    )
