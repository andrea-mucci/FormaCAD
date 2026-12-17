"""One-turn choice of measurement convention. A fit check cannot choose intent."""

import re
import secrets
from dataclasses import dataclass
from fractions import Fraction

from .clarify import label
from .evidence_check import decimal
from .ground import segment
from .obligations import OWNERS
from .projection import SIZE
from .spec import Design, require

ROUND = {
    "diameter": r"(?:circular |round )?(?:pocket|recess)",
    "bore": r"(?:common |shared )?(?:gear )?bores?",
    "shaft": r"(?:common |main )?shafts?",
    "seat": r"(?:bearing )?journals?",
    "hub": r"hub outside",
}
START = r"(?:please )?(?:(?:allow|make|use|give|set|take|specify|keep) )?(?:(?:the|a|an) )?"
IS = r"(?: *: *| (?:(?:of|is|at|to|measures|should be|must be) )?)"
FIT = r"(?:(?:the )?bores? and (?:the )?keyways?|(?:the )?keyways? and (?:the )?bores?)"
GAP = r"(?:(?:common|shared) )?(?:clearance|gap)"
SUBJECT = rf"(?:{GAP} (?:on|at|for|in) (?:both |each )?{FIT}|(?:(?:shared|common) )?{FIT} (?:clearance|gap))"
SCOPE = rf"(?:on|at|for|in) (?:both |each )?{FIT}"


@dataclass(frozen=True)
class Measurement:
    field: str
    index: int
    quantity: str

    def readings(self):
        if self.field == "gap":
            return {
                "total": "total bore and keyway clearance " + self.quantity,
                "per side": f"clearance {self.quantity} per side for the bore and keyway",
            }
        owner = dict(
            diameter="pocket", bore="gear bore", shaft="shaft", seat="journal", hub="hub outside"
        )[self.field]
        return {k: f"{owner} {k} {self.quantity}" for k in ("diameter", "radius")}


def unspecified(spans):
    """Match an entire measurement clause. Do not remove unrecognized modifiers."""
    for p in spans:
        s = " ".join(p.quote.lower().split())
        for field, role in ROUND.items():
            name = rf"(?:(?:{role}) size|size of (?:the )?(?:{role}))"
            if m := re.fullmatch(
                rf"{START}(?:{name}{IS}({SIZE})|({SIZE}) (?:for (?:the )?)?{name})", s
            ):
                yield Measurement(field, p.index, m[1] or m[2])
        if m := re.fullmatch(
            rf"{START}(?:{SUBJECT}{IS}({SIZE})|({SIZE}) {GAP} {SCOPE}|{GAP}{IS}({SIZE}) {SCOPE})", s
        ):
            yield Measurement("gap", p.index, next(n for n in m.groups() if n))


@dataclass(frozen=True)
class Choice:
    key: str
    revision: str
    question: dict
    alternatives: dict


def ask(family, original, measurement, alternatives, revision):
    """Both alternatives must bind the same owners, citations and live graph."""
    k = measurement.field
    text = original[measurement.index - 1].quote
    n = re.fullmatch(r"([0-9.]+)\s*(mm|cm)", measurement.quantity)
    value = Fraction(n[1]) * (10 if n[2] == "cm" else 1)
    options = list(measurement.readings())
    designs = []
    for option, scale in zip(options, (1, 2), strict=True):
        branch = alternatives[option]
        d = Design.parse(branch["line"])
        require(d.family == family and dict(d.items)[k] == decimal(value * scale))
        require(branch["evidence"][k]["sentence"] == measurement.index)
        if scale == 2:
            require(branch["evidence"][k]["basis"] == option)
        designs.append(d)
    require(
        [a for (a, x), (_, y) in zip(designs[0].items, designs[1].items, strict=True) if x != y]
        == [k]
    )
    require(
        len(
            {
                tuple(sorted((field, e["sentence"]) for field, e in z["evidence"].items()))
                for z in alternatives.values()
            }
        )
        == 1
    )
    key = secrets.token_urlsafe(24)
    affected = sorted(designs[0].impact({k}) - {k})
    effects = {
        opt: {field: decimal(d.resolve()[field]) for field in [k, *affected]}
        for opt, d in zip(options, designs, strict=True)
    }
    if k == "gap":
        q = (
            f"For the bore and keyway, is {measurement.quantity} the total clearance or the clearance per side? "
            f"Reply “total” for {decimal(value)} mm overall or “per side” for {decimal(2 * value)} mm overall."
        )
    else:
        q = (
            f"Does {measurement.quantity} describe the {OWNERS[family][k]} diameter or radius? "
            f"Reply “diameter” for a {decimal(value)} mm diameter or “radius” for a {decimal(2 * value)} mm diameter."
        )
    if affected:
        q += " This also changes " + ", ".join(label(family, x) for x in affected) + "."
    (op,) = [
        node["target"]
        for node in alternatives[options[0]]["coverage"]["operations"]
        if k in node["arguments"]
    ]
    result = dict(
        status="ask",
        reason="unspecified measurement basis",
        key=key,
        revision=revision,
        question=q,
        field=k,
        owner=OWNERS[family][k],
        operation=op,
        affected=affected,
        unit="mm",
        options=options,
        effects_mm=effects,
        source=dict(index=measurement.index, quote=text),
        approved=False,
    )
    return Choice(key, revision, result, alternatives)


def answer(choice, key, revision, reply):
    require(
        type(key) is str
        and type(revision) is str
        and key == choice.key
        and revision == choice.revision
    )
    require(type(reply) is str and len(reply) <= 32 and reply.isascii())
    option = reply.strip().lower()
    require(option in choice.alternatives)
    out = choice.alternatives[option]
    k = choice.question["field"]
    graph = out["coverage"]
    (p,) = segment(reply, 2, len(graph["sentences"]) + 1)
    graph["basis_confirmation"] = dict(
        field=k, choice=option, source=vars(p), original=out["evidence"][k]["sentence"]
    )
    out["evidence"][k]["confirmed_by"] = vars(p)
    out["reason"] = "measurement basis confirmed"
    return out
