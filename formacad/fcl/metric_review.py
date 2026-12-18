"""Supplementary opt-in review of module units and the scope of a bore fit.

A bare module is not a measurement in mm until the user says so. A bore
clearance does not determine the keyway width. Require separate affirmative
answers. All new questions cite unmodified spans of the original request.
"""

import re
from dataclasses import replace

from . import clause_recovery as recovery
from . import drive_evidence, relation_review, targeted_review, transmission
from .clause_map import AXES
from .decision import FAIL
from .ground import segment
from .spec import NUM, literal, require

_BARE = re.compile(rf"(?<![\w.])({NUM})(?![\w.])")
_MODULE = {"module", "gear", "gears", "pair", "wheels", "teeth", "tooth", "spur", "metric"}
_FIT = {
    "gear",
    "gears",
    "bore",
    "bores",
    "shaft",
    "shafts",
    "keyed",
    "into",
    "and",
    "fit",
    "fits",
    "clearance",
    "gap",
    "total",
    "overall",
    "diametral",
    "diametrical",
    "per",
    "side",
    "radial",
    "running",
    "mating",
    "each",
}


def _reading(span):
    raw = drive_evidence._normal(span.quote)
    require(not transmission.veto(raw))
    words = raw.lower().replace("shaft-to-bore", "shaft to bore").replace("per-side", "per side")
    if re.search(r"\bmodule\b", words):
        (number,) = _BARE.finditer(raw)
        amount = literal(number[1])
        rest = _BARE.sub(" ", words)
        require(re.fullmatch(r"[a-z ,:=]+", rest))
        tokens = rest.split()
        labels = re.findall("[a-z]+", rest)
        require(len(tokens) <= 20 and labels.count("module") == 1)
        require(set(labels) <= _MODULE | (recovery._GLUE - {"between", "per", "across"}))
        return recovery.Application("module", amount, "nominal", span.index)

    (measure,) = recovery._NUMBER.finditer(raw)
    amount = literal(measure[1])
    rest = recovery._NUMBER.sub(" ", words)
    require(re.fullmatch(r"[a-z ,:=]+", rest))
    labels = re.findall("[a-z]+", rest)
    require(len(labels) <= 30 and set(labels) <= _FIT | recovery._GLUE)
    require(len(re.findall(r"\bbores?\b", rest)) == len(re.findall(r"\bshafts?\b", rest)) == 1)
    require(len(re.findall(r"\b(?:clearance|gap)\b", rest)) == 1)
    require(labels.count("and") <= 1)
    require(not ("between" in labels and "and" not in labels))
    if "and" in labels:
        # Only a join between the two mating components is supported.
        join, surfaces = (
            labels.index("and"),
            [i for i, w in enumerate(labels) if w in {"shaft", "shafts", "bore", "bores"}],
        )
        require(surfaces[0] < join < surfaces[1])
    total = set(labels) & recovery._TOTAL
    side = transmission._SIDE.findall(rest)
    require(len(side) <= 1 and not (total and side))
    require("side" not in labels or side)
    require("per" not in labels or "per side" in rest)
    basis = "total" if total else "per_side" if side else "unspecified"
    return recovery.Application("gap", amount, basis, span.index)


def _extend(text, before, prior):
    spans = segment(text)
    core, _ = recovery._structure(spans)
    scope, members, mesh = core
    fit = recovery.fit_questions(spans)
    names = re.compile(r"\b(?:" + "|".join(m.name for m in members) + r")\b")
    settled = {r["sentence"] for r in before["fields"] if "suggestion" in r}
    applications = {}
    candidate = []
    for span in spans:
        i = span.index
        propose = i in fit or (
            i not in settled
            and re.search(r"\bmodule\b", span.quote, re.I)
            and not re.search(r"\b(?:mm|cm)\b", span.quote)
        )
        if propose and i not in (scope, mesh, *(m.sentence for m in members)):
            require(not names.search(span.quote) and i not in settled)
            try:
                reading = _reading(span)
            except FAIL:
                # The primary parser may know an expression or a fit that
                # is outside these two literal forms. Keep its exact text.
                pass
            else:
                require((i in fit) == (reading.field == "gap"))
                require(reading.field not in applications)
                applications[reading.field] = reading
                candidate.append(reading.normalized())
                continue
        candidate.append(span.quote)
    require(applications)
    # This private projection preserves sentence order. Rebind every
    # citation to the source before issuing even the first question.
    claim, plan, prompts = recovery.recover(". ".join(candidate), prior, before, clarify=True)
    require((claim.scope, claim.members, claim.mesh) == core)
    require(len(prompts) + len(applications) <= 2)
    require(not any(q["field"] in applications for q in prompts))
    plan.book.spans = spans
    plan = replace(plan, original=text)
    for q in prompts:
        q["clause"] = vars(spans[q["sentence"] - 1]).copy()
    for field, reading in applications.items():
        require(claim.dimensions[AXES.index(field)] == reading.sentence)
        facts = [*plan.facts, *(c.alternatives[0][0] for c in plan.choices[1:])]
        (fact,) = [f for f in facts if f.field == field]
        require(fact.term == reading.amount)
        if reading.basis == "unspecified":
            require(any(c.field == field for c in plan.choices))
        else:
            require(fact.basis == reading.basis)
        q = reading.question(spans)
        if field == "module":
            q["stated_unit"] = None
            q["prompt"] = (
                f"Sentence {reading.sentence} gives the module without a unit. "
                f"Do you mean a metric module of {reading.amount} mm for both gears? "
                "Choose revise for any other meaning."
            )
        prompts.append(q)
    view = targeted_review._worksheet(text, before, claim, plan)
    return plan, view, sorted(prompts, key=lambda q: q["sentence"])


class Session(targeted_review.Session):
    """Keep the original workflow whenever the first review can proceed."""

    def _plan(self, text, before):
        try:
            return super()._plan(text, before)
        except FAIL:
            require(self._clarify)
        prior, proof = relation_review._resolve(text, None, True)
        require(not proof)
        return _extend(text, before, prior)
