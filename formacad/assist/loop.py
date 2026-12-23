"""One blind generation loop. Its inputs never include a benchmark check or answer."""

import json
from time import monotonic

from formacad.fdl import revision, schema
from formacad.fdl.expr import resolve
from formacad.verify.measure import validate_shapes
from formacad.verify.requirements import evaluate, forecast

from .evidence import coverage
from .prompt import prompt
from .client import Client, Blocked


def failed(feature, exc):
    if isinstance(exc, schema.Failure):
        return exc.detail
    return schema.Failure(
        "design",
        feature,
        "valid " + feature,
        type(exc).__name__,
        "Review this field and its units or simplify the construction.",
    ).detail


def draft(request, raw, *, route="B", previous=None, baseline=False):
    state = dict(
        approved=False,
        exported=False,
        design=False,
        declined=False,
        questions=[],
        assumptions=[],
        errors=[],
        shapes={},
        document=None,
        passed=False,
        code=False,
    )
    field = "document"
    try:
        doc = schema.loads(raw)
        if isinstance(doc, dict):
            state["code"] = any(
                f.get("op") == "code"
                for p in doc.get("parts", [])
                if isinstance(p, dict)
                for f in p.get("features", [])
                if isinstance(f, dict)
            )
        schema.validate(doc, route=route)
        state.update(document=doc, assumptions=doc.get("assumptions", []))
        if doc["questions"] or "decline" in doc:
            state.update(questions=doc["questions"], declined="decline" in doc)
            return state
        field = "params"
        values = resolve(doc["params"])
        field = "evidence"
        coverage(request, doc)
        field = "history"
        if previous is None:
            schema.require(doc["history"] == [], "empty initial history", "history")
        else:
            state["document"] = revision.record(previous, doc)
        field = "geometry"
        if route == "D":
            from formacad.inspect.sandbox import cad_shapes

            shapes = cad_shapes(doc["source"], {k: float(q.value) for k, q in values.items()})
        else:
            from formacad.compile.part import build

            shapes = build(doc)
        validate_shapes(shapes)
        state.update(shapes=shapes, design=True)
        field = "checks"
        checks = doc["checks"] + [
            dict(id="nonoverlap", metric="interference", expected=0, tol=1e-7)
        ]
        state["errors"] = evaluate(shapes, checks, resolved=values)
        if not baseline:
            state["errors"].extend(forecast(doc["checks"]))
        state["passed"] = not state["errors"]
    except Exception as exc:
        state["errors"] = [failed(field, exc)]
    return state


def solve(client, request, *, route="B", previous=None, repairs=3):
    """B1 is the first element. New turns always start at the prior final revision."""
    if route not in ("B", "D") or type(repairs) is not int or not 0 <= repairs <= 3:
        raise ValueError("invalid design route or repair count")
    if route == "D":
        from formacad.inspect.sandbox import cad_ready

        if not cad_ready():
            raise Blocked("D isolation unavailable")
    if isinstance(client, Client):
        client.begin(request, route, previous)
    else:
        messages = prompt(route, request, previous)
    attempts = []
    for _ in range(1 + repairs):
        start = monotonic()
        try:
            raw, usage = (
                client.complete() if isinstance(client, Client) else client(request, messages)
            )
        except Blocked as exc:
            exc.partial = attempts
            raise
        result = draft(request, raw, route=route, previous=previous)
        result.update(usage=usage, elapsed=monotonic() - start)
        attempts.append(result)
        if isinstance(client, Client):
            client.observe(result)
            if not result["errors"]:
                break
            continue
        if not result["errors"]:
            break
        feedback = json.dumps(result["errors"][:16], default=str, ensure_ascii=False)[:5000]
        messages = messages[:2] + [
            dict(role="assistant", content=raw[:30000]),
            dict(role="user", content="Local checks failed. Repair the whole draft. " + feedback),
        ]
    return attempts
