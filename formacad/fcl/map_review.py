"""Review a proposed evidence map, without delegating the design to an LLM.

The original worksheet has priority. On a stall, require local witnesses
for every structural claim and independently parse every measurement.
A screen for candidate questions is not a proof of user intent. Only the
user can confirm the complete inventory and mesh, then assign direction.
"""

import copy
import json
import re
import secrets
from collections import defaultdict
from dataclasses import replace

from . import clause_map, conversation, mesh_review, pair_evidence, partial, relation_review
from .decision import FAIL
from .drive_evidence import Member, _normal
from .ground import segment
from .locators import MODELS
from .spec import digest, require
from .transmission import FAMILY, ROLES

# Screen the *entire* cited sentence, not a crop supplied by an interpreter.
# An unknown modifier is a reason to abstain. These are token sets, not
# patterns for inferring count ownership or the direction of a mesh.
_COMMON = set(
    """
a an the this these those my our i we me us please want like need would to for
of in on into between by at as with from is are be have has do will shall should
must can could you it its their make design model use show draw create put two
both pair gear gears spur external wheel wheels gearwheel gearwheels member members
""".split()
)
_SCOPE = _COMMON | set(
    """
transmission gearbox train one single stage keyed shafts keys assembly layout
just only exactly simple small mock up bench test workshop rig demonstrator
demonstration prototype project sketch drawing build set out prepare plan lay
using draft working parametric mechanical cad around consisting comprising made
and with for here following case task request please help need machine
""".split()
)
_DECL = _COMMON | set(
    """
teeth tooth count cut carries carry gets give assign takes set needs requires
called named name label labelled labeled mark designate total exactly machine
machined specify provide number fit has carrying having count comes goes
""".split()
)
_MESH = _COMMON | set(
    """
and together each other one another directly externally run mesh meshes meshing
meshed mate mates mating mated engage engages engaged engagement intermesh
intermeshes intermeshing teeth tooth them they against through form take
place set keep bring let positions position directly direct touch meet arrange
sit sits run runs come comes stay as working paired go goes
""".split()
)
_CONTACT = re.compile(r"\b(?:inter)?mesh(?:es|ed|ing)?\b|\b(?:engag\w*|mat(?:e|es|ing|ed))\b", re.I)
_HEADING = re.compile(r"\b(?:transmission|gearbox|train|stage|pair|gears)\b", re.I)
_MODIFIERS = set(
    """
optional extra another other third idler spare motor load pinion internal helical
bevel additional add unknown unconfirmed upper lower next final first second remove
omit delete larger smaller left right more fewer not neither plus minus subtract
""".split()
)
_TOOTH = re.compile(r"\b(?:teeth|tooth)\b", re.I)


def _screen(quote, allowed):
    require(re.fullmatch(r"[a-zA-Z ,:\-!&]+", quote))
    words = re.findall("[a-z]+", quote.lower())
    require(0 < len(words) <= 32 and set(words) <= allowed)


def _witnesses(spans, scope, members, mesh):
    names = {m.name for m in members}
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b")
    for m in members:
        # A nearby numeral is insufficient. Require a unique, indivisible
        # cardinal, tooth evidence and exactly one possible named owner.
        raw = _normal(spans[m.sentence - 1].quote)
        require(pattern.findall(raw) == [m.name])
        require(m.name.lower() not in _DECL | _MESH | _SCOPE | _MODIFIERS)
        raw = pattern.sub(" ", raw)
        require(re.findall(r"\b[0-9]+\b", raw) == [m.count])
        require(
            re.search(
                rf"\b(?:{m.count}[- ](?:tooth|teeth)|tooth count\b.*\b{m.count})\b", raw, re.I
            )
        )
        require(
            not re.search(
                r"[-+]\s*\d|\b(?:two|both|pair|from|gears|wheels|members|fit)\b", raw, re.I
            )
        )
        require(len(re.findall(r"\b(?:gear|wheel|gearwheel|member)\b", raw, re.I)) <= 1)
        require(len(_TOOTH.findall(raw)) == 1)
        _screen(re.sub(rf"\b{m.count}\b", " ", raw), _DECL)
    header = _normal(spans[scope - 1].quote)
    require(not pattern.search(header) and _HEADING.search(header))
    title = header.casefold().replace("-", " ")
    require(
        len(re.findall(r"\b(?:stage|pair|train|gearbox)\b", title))
        == len(set(re.findall(r"\b(?:stage|pair|train|gearbox)\b", title)))
    )
    require(len(re.findall(r"\b(?:gears?|wheels?|gearwheels?|members?)\b", title)) <= 1)
    require(
        not re.search(
            r"\btwo (?:\w+ )*?stage\b|\b(?:one|single) (?:(?:spur|external|keyed) )*(?:wheel|member|gear|gearwheel)\b(?! (?:stage|pair|transmission|train)\b)",
            title,
        )
    )
    require(
        not re.search(
            r"\b(?:and|with) (?:a |one )?(?:spur )?(?:gear|wheel|member|gearwheel|pair|stage)$",
            title,
        )
    )
    _screen(header, _SCOPE)
    edge = _normal(spans[mesh - 1].quote)
    hits = pattern.findall(edge)
    if hits:
        require(len(hits) == 2 and set(hits) == names)
    else:
        require(
            re.search(r"\b(?:gears|wheels|members|they|them|pair|both|each other)\b", edge, re.I)
        )
    frame = pattern.sub(" ", edge)
    require(len(_CONTACT.findall(frame)) == 1)
    rest = re.sub(r"\b(?:each other|one another)\b", "", frame.lower())
    require(not re.search(r"\b(?:other|another|each|one|a|an)\b", rest))
    if hits:
        require(not re.search(r"\b(?:two|pair|both|them|they)\b", rest))
        # A gear noun may only qualify one of the two cited names.
        named = pattern.sub("@", edge).lower()
        named = re.sub(
            r"\b(?:gear|wheel|member|gearwheel)s? @|@ (?:gear|wheel|member|gearwheel)\b", "@", named
        )
        require(not re.search(r"\b(?:gear|wheel|member|gearwheel)s?\b", named))
    else:
        require(len(re.findall(r"\b(?:gears?|wheels?|members?|pair|gearwheels?)\b", rest)) <= 1)
    _screen(frame, _MESH)
    return pattern


def _bind(spans, text, prior, scope, members, mesh):
    pattern = _witnesses(spans, scope, members, mesh)
    clauses = []
    declarations = {m.sentence: m for m in members}
    for s in spans:
        if s.index == scope:
            clause = "Transmission"
        elif s.index == mesh:
            clause = "The two gears mesh"
        elif s.index in declarations:
            m = declarations[s.index]
            clause = f"Gear {m.name} has {m.count} teeth"
        else:
            require(not pattern.search(s.quote))
            clause = pair_evidence._quantity(s)
        clauses.append(clause)
    # Frozen parser checks closure, alternatives, units, expressions, fit
    # basis and every prior suggestion. No measurement text comes from a map.
    draft = relation_review._plan(". ".join(clauses), prior)
    choice = draft.choices[0]
    require(choice.members == members and choice.relation == mesh)
    facts = list(draft.facts) + [c.alternatives[0][0] for c in draft.choices[1:]]
    cited = {f.field: f.sentence for f in facts}
    refs = tuple(cited.get(k, 0) for k in clause_map.AXES)
    checked = clause_map.Map(scope, members, mesh, refs).validate(len(spans))
    draft.book.spans = spans
    return checked, replace(draft, original=text)


def _locate(spans):
    """Model-free comparison. Require a unique proposal before verification."""
    members, scopes, edges = [], [], []
    for span in spans:
        raw = span.quote
        if _CONTACT.search(raw):
            edges.append(span.index)
        elif _TOOTH.search(raw) and re.search(r"\b\d+\b", raw):
            (name,) = [
                t for t in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", raw) if t.lower() not in _DECL
            ]
            (count,) = re.findall(r"\b[0-9]+\b", raw)
            members.append(Member(name, count, span.index))
        elif _HEADING.search(raw):
            scopes.append(span.index)
    (scope,), (a, b), (edge,) = scopes, members, edges
    return scope, (a, b), edge


def _select(text, prior, outputs, local, minimum):
    spans = segment(text)
    if local:
        checked, plan = _bind(spans, text, prior, *_locate(spans))
        return checked, plan, ["local"]
    proposals = defaultdict(list)
    for source, raw in sorted(outputs.items()):
        try:
            proposals[clause_map.parse(raw, len(spans))].append(source)
        except FAIL + (RecursionError,):
            continue
    valid = []
    for candidate, sources in proposals.items():
        try:
            checked, plan = _bind(
                spans, text, prior, candidate.scope, candidate.members, candidate.mesh
            )
            require(candidate == checked)
            valid.append((candidate, plan, sources))
        except FAIL:
            continue
    (result,) = valid
    require(len(result[2]) >= minimum)
    return result


def _preview(text, before, outputs, local, minimum):
    prior, proof = relation_review._resolve(text, None, True)
    require(not proof)
    claim, plan, sources = _select(text, prior, outputs, local, minimum)
    view = relation_review._show(plan, (), None, partial._present(plan, ()))
    require((view["question"] or {}).get("kind") == "relationship")
    require(not view["warnings"] and set(ROLES) <= set(view["open_fields"]))
    partial._stable(before, view, ())
    q = mesh_review._question(plan)
    review = dict(
        scope=vars(plan.book.spans[claim.scope - 1]).copy(),
        declarations=[vars(plan.book.spans[m.sentence - 1]).copy() for m in claim.members],
        dimensions=dict(zip(clause_map.AXES, claim.dimensions, strict=True)),
        sources=sources,
    )
    q["prompt"] = (
        "Review the full scope and both quoted declarations. Confirm exactly these two "
        "gears and tooth counts, with no additional constraints in these clauses. " + q["prompt"]
    )
    q["map"] = review
    q["map_support"] = sorted({claim.scope, *q["support"]})
    q["map_revision"] = digest(
        json.dumps([text, review, q["clause"], q["participants"]], sort_keys=True)
    )
    q["token"] = secrets.token_urlsafe(24)
    view["question"] = q
    return plan, view


class Session(mesh_review.Session):
    """The map can only open an evidence question. No CAD execution."""

    def __init__(self, *, two_gears=False, local=False, minimum=2):
        super().__init__(two_gears=two_gears)
        require(type(local) is bool and type(minimum) is int and minimum in (1, 2, 3))
        self._local, self._minimum = local, minimum
        self._map = None

    def start(self, text, outputs=None):
        self._map = self._pending = self._proof = self._completed = None
        self._confirm = self._accepted = None
        require(
            outputs is None
            or (not self._local and type(outputs) is dict and outputs.keys() <= set(MODELS))
        )
        before = super().start(text)
        if (
            not self._two_gears
            or not (outputs or self._local)
            or conversation._family(text) != FAMILY
            or before["question"]
            or before.get("component_proof")
            or not set(ROLES) <= set(before["open_fields"])
        ):
            return before
        try:
            plan, view = _preview(text, before, outputs, self._local, self._minimum)
        except FAIL:
            return before
        self._confirm = plan, view
        self._map = view["question"]["map"]
        return copy.deepcopy(view)

    def reply(self, answer):
        confirming = self._map and self._confirm
        if confirming:
            q = self._confirm[1]["question"]
            try:
                require(type(answer) is dict)
                if answer.get("value") != "revise":
                    value = answer.get("value")
                    require(type(value) is dict and value.get("confirm_map") == q["map_revision"])
                    answer = answer | {
                        "value": {k: v for k, v in value.items() if k != "confirm_map"}
                    }
            except FAIL:
                self._confirm = None
                raise
        view = super().reply(answer)
        if confirming and self._accepted:
            self._accepted.update(map=copy.deepcopy(self._map), map_revision=q["map_revision"])
            view = mesh_review._after(self._pending[2], self._accepted)
        return view


def review(text, outputs=None, **options):
    view = Session(**options).start(text, outputs)
    if view["question"]:
        view["question"].pop("token", None)
    return view
