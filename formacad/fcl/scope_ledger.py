"""One-stage evidence. Keep what was measured apart from where it applies."""

import copy
import re
from dataclasses import dataclass, replace

from . import clause_recovery as recovery
from . import dimensions, map_review, metric_review, pair_evidence, targeted_review, transmission
from .decision import FAIL
from .partial import _MEASURES
from .spec import NUM, TERM, literal, require
from .transmission import Assignment

# These names identify interfaces, not the two gears' power-flow roles.
BORE = "shaft_to_bore"
KEY = "key_to_keyway"


# Directed inequalities describe a positive difference of *diameters*.
# Each expression must consume two typed operands and one offset. Do not
# infer sign from geometric feasibility, or accept an absolute tolerance.
_DET = r"(?:(?:the|both|each|every|each of the|its|their|a|corresponding|mating) ){0,2}"
_BORE = rf"{_DET}(?:(?:gear )?bores?(?: diameters?)?|diameters? of {_DET}(?:gear )?bores?)"
_SHAFT = rf"{_DET}(?:shafts?(?: diameters?| od)?|diameters? of {_DET}shafts?)"
_OFFSET = rf"({NUM}) *mm"
_BE = r"(?:(?:must|shall|should|will) )?(?:(?:be|is|are|to be) )?"
_VERB = r"(?:(?:please )?(?:make|cut|size|machine|set) )?"


def _comparisons(left, right, words):
    frame = rf"{_VERB}{left} {_BE}"
    relation = rf"(?:{words}) than {right}"
    return (
        re.compile(frame + rf"{_OFFSET} {relation}"),
        re.compile(frame + rf"{relation} by {_OFFSET}"),
    )


_FORMS = (
    *_comparisons(_BORE, _SHAFT, "larger|greater|bigger|wider"),
    *_comparisons(_SHAFT, _BORE, "smaller|less|narrower"),
    re.compile(
        rf"{_VERB}{_BORE} (?:(?:must|shall|should|will|to) )?exceeds? {_SHAFT} by {_OFFSET}"
    ),
)


def _difference(span):
    raw = " ".join(span.quote.lower().split())
    hits = {literal(m[1]) for frame in _FORMS if (m := frame.fullmatch(raw))}
    if hits:
        (value,) = hits
        return recovery.Application("gap", value, "total", span.index)


def interfaces(spans):
    """Check original owners, including aliases normalized away by legacy readers."""
    cleaned = [replace(s, quote=" ".join(s.quote.split())) for s in spans]
    single = recovery.fit_questions(cleaned)
    for span in cleaned:
        raw = span.quote.lower()
        # A number counting pieces cannot establish even a tentative module.
        if re.search(r"\bmodule\b", raw):
            require(
                not re.search(
                    r"\b\d+(?:\.\d+)?[- ]+(?:(?:keyed|external|spur|gear) )*(?:gears?|wheels?|members?|teeth|tooth)\b"
                    r"|\bmodule (?:for|on|between|across|with) \d+\b",
                    " ".join(raw.split()),
                )
            )
        words = set(re.findall("[a-z]+", raw))
        bore = bool(words & {"bore", "bores"})
        shaft = bool(words & {"shaft", "shafts"})
        key = bool(words & {"keyway", "keyways", "key", "keys"})
        if "between" in words and words & {"gap", "clearance", "fit", "allowance"}:
            # Distances between two shafts (or two keys) are not fit gaps.
            surfaces = re.findall(r"\b(shafts?|bores?|keys?|keyways?)\b", raw)
            require(len(surfaces) == 2 and "and" in words)
            require(
                {s.removesuffix("s") for s in surfaces} in ({"shaft", "bore"}, {"key", "keyway"})
            )
        if bore and shaft and not key:
            single.add(span.index)
        elif (bore or shaft) != key and re.search(
            r"\b(?:allowance|(?:total|diametral) (?:running )?fit)\b", raw
        ):
            single.add(span.index)
    return single


def _surface(raw):
    words = set(re.findall("[a-z]+", raw.lower()))
    bore = bool(words & {"shaft", "shafts", "bore", "bores", "diameter"})
    key = bool(words & {"key", "keys", "keyway", "keyways"})
    require(bore != key)
    return BORE if bore else KEY


def _literal(span):
    # Hyphens internal to a compound noun are not the sign of a number.
    s = replace(span, quote=re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", span.quote))
    if difference := _difference(span):
        return difference, False
    # In a closed pair a possessive can bind the two mating surfaces.
    # Require exactly one of each and keep the original citation.
    raw = s.quote.lower()
    if re.search(r"\bbores?\b", raw) and re.search(r"\bshafts?\b", raw):
        raw = re.sub(
            r"\b(?:its|their|corresponding|mating) (?=(?:gear )?(?:bores?|shafts?)\b)", "the ", raw
        )
        raw = re.sub(r"\bfrom (?=(?:the )?(?:gear )?(?:bores?|shafts?)\b)", "to ", raw)
        s = replace(s, quote=raw)
    try:
        reading = metric_review._reading(s)
        return reading, reading.field == "module"
    except FAIL:
        pass
    try:
        return recovery._application(s), False
    except FAIL:
        # A single unitless nominal length can be reviewed, never guessed.
        # Check the whole augmented clause. Exclude fits, which would
        # otherwise conflate unit, convention and ownership in one reply.
        (number,) = metric_review._BARE.finditer(s.quote)
        end = number.end()
        require(not s.quote[end:].strip())
        trial = replace(s, quote=s.quote[:end] + " mm" + s.quote[end:])
        candidate = recovery._application(trial)
        require(candidate.field != "gap")
        return candidate, True


def _read(span):
    try:
        normalized = replace(span, quote=pair_evidence._quantity(span))
        (fact,), pair = transmission.read(normalized)
        require(not pair)
        return fact
    except FAIL:
        return None


@dataclass(frozen=True)
class Requirement:
    fact: Assignment
    check: str
    surface: str | None = None

    def question(self, spans):
        f = self.fact
        q = recovery.Application(f.field, f.term, f.basis, f.sentence).question(spans)
        q["check"] = self.check
        if self.check == "unit":
            q.update(
                stated_unit=None,
                prompt=(
                    f"Is the {_MEASURES[f.field]} {f.term} mm? "
                    "Choose revise for another unit or scope."
                ),
            )
        if self.surface:
            bore, key = "shaft-to-bore clearance", "key-to-keyway clearance"
            source, other = (bore, key) if self.surface == BORE else (key, bore)
            basis = {
                "unspecified": "The total or per-side convention is still open.",
                "total": "This is the total clearance.",
                "per_side": "This is the clearance per side.",
            }[f.basis]
            amount = f.term + (" mm" if not TERM.fullmatch(f.term) else "")
            q.update(
                source_surface=self.surface,
                options=["both_fits", "different_fits", "revise"],
                prompt=(
                    f"Does the {source} of {amount} also apply to the {other}? {basis} "
                    "Choose different_fits if they require separate values. "
                    "Choose revise if this reading is wrong."
                ),
            )
        return q


def _propose(span, single):
    fact = _read(span)
    if fact and not single:
        return
    if single and fact:
        # Even a complete prior measurement does not establish a second owner.
        require(fact.field == "gap")
        return Requirement(fact, "ownership", _surface(span.quote)), span
    reading, bare = _literal(span)
    require(not single or reading.field == "gap")
    fact = Assignment(reading.field, reading.amount, span.index, reading.basis)
    surface = _surface(span.quote) if single else None
    check = "ownership" if single else "unit" if bare else "application"
    return Requirement(fact, check, surface), replace(span, quote=reading.normalized())


def _records(plan):
    facts = list(plan.facts)
    for choice in plan.choices[1:]:
        # Only the convention varies. Never store the first interpretation as fact.
        (a,), (b,) = choice.alternatives
        require(a.field == "gap" and replace(a, basis=b.basis) == b)
        facts.append(replace(a, basis="unspecified"))
    return {f.field: f for f in facts}


def _affected(rows, pending):
    blocked = set(pending)
    for row in rows:
        if blocked.intersection(row.get("path", ())):
            blocked.add(row["field"])
    return blocked


def withhold(view, pending):
    """Mask the proposed *shared* assignments including their downstream values."""
    out = copy.deepcopy(view)
    # The legacy fit preview embeds computed bore and keyway sizes even
    # while the inputs are pending. Withhold all private projections.
    for key in ("fit_check", "range_mm"):
        out.pop(key, None)
    blocked = _affected(out["fields"], pending)
    for i, row in enumerate(out["fields"]):
        if row["field"] in blocked:
            out["fields"][i] = dimensions._blank(row, "withheld")
    out["open_fields"] = [r["field"] for r in out["fields"] if "suggestion" not in r]
    return out


@dataclass(frozen=True)
class Ledger:
    facts: dict
    requirements: dict
    spans: list

    def entries(self, replies):
        decisions = {r["field"]: r for r in replies}
        for field, f in self.facts.items():
            step = self.requirements.get(field)
            decision = decisions.get(field)
            state = "supported"
            if step:
                state = "pending"
                if decision:
                    state = (
                        "confirmed" if decision["value"] in ("apply", "both_fits") else "rejected"
                    )
            yield dict(
                field=field,
                term=f.term,
                basis=f.basis,
                clause=vars(self.spans[f.sentence - 1]).copy(),
                unit=None if step and step.check == "unit" and state != "confirmed" else "mm",
                depends_on=m[1] if (m := TERM.fullmatch(f.term)) else None,
                source_surface=step.surface if step else None,
                check=step.check if step else None,
                state=state,
            )


def prepare(text, spans, before, prior, single):
    """Compile separate decisions. The joint projection never reaches the caller."""
    core, normalized = recovery._structure(spans)
    scope, members, mesh = core
    structural = {scope, mesh, *(m.sentence for m in members)}
    names = re.compile(r"\b(?:" + "|".join(m.name for m in members) + r")\b")
    require(single.isdisjoint(structural))
    requirements = {}
    for span in spans:
        if span.index in structural:
            continue
        require(not names.search(span.quote))
        try:
            proposal = _propose(span, span.index in single)
        except FAIL:
            # Leave complex expressions to the full deterministic checker.
            require(span.index not in single)
            continue
        if proposal:
            step, normalized[span.index - 1] = proposal
            require(step.fact.field not in requirements)
            requirements[step.fact.field] = step
    require(requirements)
    claim, plan = map_review._bind(normalized, text, prior, *core)
    facts = _records(plan)
    require(all(facts[k] == step.fact for k, step in requirements.items()))
    plan.book.spans = spans
    view = targeted_review._worksheet(text, before, claim, plan)
    return Ledger(facts, requirements, spans), plan, view
