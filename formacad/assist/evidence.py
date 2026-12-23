"""Source positions are Unicode offsets, half-open. No vocabulary gate."""

import ast
import re
from dataclasses import asdict, dataclass
from fractions import Fraction

from formacad.fdl.schema import Failure, text

_NUMBER = re.compile(
    r"(?P<value>[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:[ \t]*(?P<unit>mm|cm|inches|inch|in|millimet(?:er|re)s?|µm|μm|um|m|deg|rad|°|\"|%)(?![a-z]))?",
    re.I,
)
_UNITS = {
    "count": ("1", 1),
    "mm": ("mm", 1),
    "cm": ("mm", 10),
    "m": ("mm", 1000),
    "in": ("mm", Fraction("25.4")),
    "um": ("mm", Fraction(1, 1000)),
    "deg": ("deg", 1),
    "rad": ("rad", 1),
    "1": ("1", 1),
    "%": ("1", Fraction(1, 100)),
}
_ALIAS = {"µm": "um", "μm": "um", "°": "deg", '"': "in", "inch": "in", "inches": "in"}


@dataclass(frozen=True)
class Evidence:
    id: int
    sentence: int
    start: int
    end: int
    value: str
    unit: str


def extract(request):
    if not text(request) or len(request) > 24000:
        raise Failure("input", "request", "1..24000 characters", None, "Provide a bounded request.")
    spans = []
    numbers = []
    left = 0
    for end in re.finditer(r"[;!?\n]+|\.(?=\s|$)|\Z", request):
        chunk = request[left : end.start()]
        if chunk.strip():
            start = left + len(chunk) - len(chunk.lstrip())
            spans.append(dict(id=len(spans) + 1, start=start, text=chunk.strip()))
            for m in _NUMBER.finditer(chunk):
                numbers.append(
                    Evidence(
                        len(numbers) + 1,
                        len(spans),
                        left + m.start(),
                        left + m.end(),
                        m["value"],
                        m["unit"] or "",
                    )
                )
        left = end.end()
    return dict(sentences=spans, numbers=[asdict(n) for n in numbers])


def _scaled(value, unit):
    if not isinstance(value, str) or len(value) > 48 or re.search(r"[eE][+-]?\d{3}", value):
        raise ValueError
    key = unit.lower()
    dimension, factor = _UNITS["mm" if key.startswith("millimet") else _ALIAS.get(key, key)]
    return dimension, Fraction(value.replace("−", "-")) * factor


def _references(tree):
    if type(tree) is dict:
        for k, v in tree.items():
            if k == "face" and tree.get("op") != "gear":
                continue
            if k not in {
                "id",
                "op",
                "kind",
                "meaning",
                "part",
                "feature",
                "mode",
                "sketch",
                "sketches",
                "inner",
                "source",
                "tool",
                "a",
                "b",
                "plane",
                "path",
                "axis",
                "size",
            }:
                yield from _references(v)
    elif type(tree) is list:
        for entry in tree:
            yield from _references(entry)
    elif type(tree) is str:
        yield from re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", tree)


def coverage(request, doc):
    """Match literal sources to named, referenced parameters, including derived chains."""
    facts = extract(request)["numbers"]

    def need(ok, feature, expected, measured=None):
        if not ok:
            raise Failure(
                "evidence",
                feature,
                expected,
                measured,
                "Bind each number to a used parameter or give an explicit unused reason.",
            )

    recorded = set()
    for r in doc["requirements"]:
        ids = r.get("numbers", [])
        need(
            type(ids) is list and all(type(i) is int for i in ids), r["id"], "integer evidence IDs"
        )
        recorded.update(ids)
    omitted = {}
    for entry in doc.get("unused", []):
        need(
            type(entry) is dict
            and type(entry.get("id")) is int
            and text(entry.get("reason"))
            and entry["id"] not in omitted,
            "unused",
            "unique IDs with reasons",
        )
        omitted[entry["id"]] = entry["reason"]
    need(
        not recorded.intersection(omitted)
        and recorded.union(omitted) == set(range(1, len(facts) + 1)),
        "numbers",
        "complete coverage",
        sorted(recorded.union(omitted)),
    )
    links = doc.get("bindings", {})
    need(set(links) == {str(i) for i in recorded}, "bindings", "one binding per used number")
    params = doc["params"]
    if "source" in doc:
        active = {
            node.slice.value
            for node in ast.walk(ast.parse(doc["source"]))
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "p"
            and isinstance(node.slice, ast.Constant)
        }
    else:
        active = set(_references([doc["parts"], doc["assembly"], doc["ports"]]))
    for _ in range(len(params)):
        additions = set(_references([params[k].get("expr", "") for k in active & params.keys()]))
        if additions <= active:
            break
        active.update(additions)
    for i in recorded:
        fact = facts[i - 1]
        name = links[str(i)]
        need(
            type(name) is str and name in active and name in params,
            str(i),
            "referenced parameter",
            name,
        )
        source = params[name]
        try:
            a = _scaled(fact["value"], fact["unit"] or source["unit"])
            b = _scaled(source["value"], source["unit"])
        except (ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
            need(False, name, "literal of compatible units")
        need(a == b, name, fact["value"] + fact["unit"], source["value"])
    return facts
