"""Refuse incomplete text bindings. Only publish checked, review-only design drafts."""

from collections import Counter
import math
from pathlib import Path
import tempfile

import cadquery as cq

from formacad.data.design_schema import Program
from formacad.inspect import design_checks, design_language
from formacad.kernel import design
from formacad.models import design_text as text

MINIMUM = 0.95


def guard(request, proposal, vocabulary, *, threshold=MINIMUM, extended=False):
    """A veto, never a repair. Count every quantity including fixed drill cardinality."""
    program = proposal.program
    if not program:
        return proposal
    if not math.isfinite(proposal.confidence) or proposal.confidence < threshold:
        return text.Proposal(None, "uncertain")
    if extended:
        problem = design_language.objection(request, program, vocabulary)
        if problem:
            return text.Proposal(None, problem)
    elif set(request.tokens).difference(vocabulary):
        return text.Proposal(None, "unfamiliar-language")
    for pos, token in enumerate(request.tokens):
        if token in text.LENGTH_UNITS | text.ANGLE:
            if pos == 0 or request.tokens[pos - 1] != text.SPECIAL[2]:
                return text.Proposal(None, "misplaced-unit")
    # These words mark unsupported features even when training makes them familiar.
    if set(request.tokens) & {"logo", "bevel", "threaded", "hexagonal", "hinged", "handle", "slot"}:
        return text.Proposal(None, "unsupported-feature")
    if "round every edge" in " ".join(request.tokens):
        return text.Proposal(None, "unsupported-feature")
    expected = Counter()
    for name, value in program.values.items():
        kind = "count" if name in {"ribs", "drains"} else "angle" if name == "twist" else "length"
        expected[kind, value] += 1
    actual = Counter()
    corners = 0
    for i, pos in enumerate(request.positions):
        after = request.tokens[pos + 1 : pos + 3]
        unit = after[0] if after else ""
        if (extended and design_language.fixed_quantity(program, request, i)) or (
            after == ("corner", "holes") and request.numbers[i] == "4" and "drill" in program.ops
        ):
            corners += 1
            continue
        if unit in text.LENGTH_UNITS:
            actual["length", text.copy_number(request, i, "diameter")] += 1
        elif unit in text.ANGLE:
            actual["angle", float(request.numbers[i])] += 1
        elif request.numbers[i].isdecimal():
            actual["count", float(request.numbers[i])] += 1
        else:
            return text.Proposal(None, "missing-unit")
    if actual != expected or corners > 1:
        return text.Proposal(None, "unaccounted-quantity")
    try:
        design.validate(program)
    except ValueError:
        return text.Proposal(None, "invalid-design")
    return proposal


def read_graph(record):
    if not isinstance(record, dict):
        raise ValueError("invalid design")
    program = Program.from_dict(record.get("program"))
    if not design.matches_graph(program, record):
        raise ValueError("edited or stale graph, regenerate from the original")
    return program


def inspect(program: Program, folder: Path, *, drawings=None, components=False):
    """Check all solids against a drawing, both in memory and after round-trip."""
    target = program if drawings is None else drawings
    parts = design.build(program)
    direct = design_checks.check(target, parts)
    if not direct or not all(direct.values()):
        raise ValueError("drawing check failed")
    step = folder / "assembly.step"
    cq.Compound.makeCompound(list(parts.values())).exportStep(str(step))
    reopened = design_checks.reopen(target, step)
    if not reopened or not all(reopened.values()):
        raise ValueError("STEP check failed")
    if components:
        for name, body in parts.items():
            body.exportStep(str(folder / f"{name}.step"))
        # Re-read per-body exports as a single named assembly before publishing.
        exchanged = {}
        for name in parts:
            (shape,) = cq.importers.importStep(str(folder / f"{name}.step")).vals()
            exchanged[name] = shape
        check_parts = design_checks.check(target, exchanged)
        if not check_parts or not all(check_parts.values()):
            raise ValueError("component STEP check failed")
    return {"direct": direct, "reopened": reopened, "components": components}


def revision(program, expected, scratch):
    """Measure an original and an edit against separately computed drawings."""
    key = "length" if expected.ops[0] == "plate" else "diameter"
    result = {"direct": False, "edited": False}
    try:
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            folder = Path(name)
            inspect(program, folder, drawings=expected)
            result["direct"] = True
            modified = design.edit(program, **{key: program.values[key] + 2})
            target = Program(expected.ops, {**expected.values, key: expected.values[key] + 2})
            if modified != target:
                raise ValueError("wrong edit")
            (folder / "edited").mkdir()
            inspect(modified, folder / "edited", drawings=target)
            result["edited"] = True
    except Exception as exc:
        result["failure"] = type(exc).__name__
    return result
