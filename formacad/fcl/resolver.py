"""Reconcile typed proposals globally. A vote cannot prove a measurement or an operation."""

from dataclasses import replace

from . import clauses, fusion, mentions
from .evidence_check import marks
from .ground import Reading, segment
from .obligations import OWNERS, Issue, plain
from .operations import graph
from .spec import TERM, Design, require
from .witness import has


def check_field(f, k, value, p):
    """Use a cited source even when several interpreters give the same number."""
    p = replace(p, quote=p.quote.replace("-", " "))
    s = plain(p.quote)
    if f == "plate":
        if (
            k in ("length", "width", "thickness")
            and not TERM.fullmatch(value)
            and has(r"pocket|recess", s)
            and not has("stock|plate|blank|slab|x|y|z", s)
        ):
            raise Issue("stock dimension assigned to cut", p.index, p.quote)
        if k == "length":
            require(not has("length (?:in|along) y|y length", s))
        if k == "width":
            require(not has("width (?:in|along) x|x width", s))
    if k == "face" and f == "spindle":
        require(has("hub|its axial width", s))
    if (
        k == "gap"
        and not fusion.role(k, s)
        and has("per side|each side|allow|fit|fits", s)
        and has("bores?|keyways?", s)
    ):
        # Use the same original start positions, normalizing only the missing role cue.
        e = clauses.evidence(k, value, replace(p, quote=p.quote + " clearance"))
        return dict(e, clause=p.quote)
    if k in ("driver", "driven") and not TERM.fullmatch(value):
        if (
            has("driver|driving|input|pinion|motor", s)
            and has("driven|output|follower", s)
            and len(marks(s)) == 1
        ):
            raise Issue("ambiguous gear owner", p.index, p.quote)
    return clauses.evidence(k, value, p)


def finish(plan, receipt, z):
    # Recompile the typed graph with the new source span. Do not copy stale pending nodes.
    d = Design.parse(z["line"])
    v = dict(d.items)[plan.missing]
    e = z["evidence"][plan.missing]
    answer = segment(e["clause"], 2, len(plan.spans) + 1)[0]
    facts = plan.facts + ((plan.missing, v, answer.index),)
    done = Reading(plan.family, plan.spans + (answer,), facts)
    require(done.factmap() == dict(d.items))
    row = dict(
        index=answer.index,
        quote=answer.quote,
        counts=[],
        kind="answer",
        bindings=[
            dict(
                field=plan.missing,
                component=z["evidence"][plan.missing].get(
                    "component", OWNERS[d.family][plan.missing]
                ),
                binding=v,
                sentence=answer.index,
            )
        ],
    )
    result = graph(done, z["evidence"], receipt["sentences"] + [row])
    mentions.demands(done, result)
    return dict(
        result,
        reconciliation=receipt["reconciliation"]
        + [dict(field=plan.missing, source="typed reply", support=0, candidates=1)],
    )
