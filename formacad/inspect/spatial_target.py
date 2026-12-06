"""Conservative association in an explicitly shared world XY frame, in millimetres."""

import hashlib
import math

import numpy as np

from formacad.data import opposing
from formacad.data.compound_examples import FIELDS
from formacad.kernel import axial_program, compound_stock
from formacad.kernel.axial_program import require
from formacad.models import cut_recognition

RADIUS_MM = 2.0
SPAN_LIMIT_MM = 0.5


def camera_digest(obs):
    """Bind all six ray images, including evidence outside the selected opening."""
    digest = hashlib.sha256()
    for key in FIELDS:
        value = np.asarray(obs[key])
        digest.update(f"{key}:{value.dtype.str}:{value.shape}:".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def nominal(program):
    x, y, _ = program["center"]
    if "schema" not in program:
        axial_program.validate(program)
        return [(None, [x, y], int(program["through"]))]
    compound_stock.validate(program)
    return [
        (
            name,
            [x + dx, y + dy],
            int(group["depth"] == "through") + 2 * int(group["counterbore"] is not None),
        )
        for name, group in program["groups"].items()
        for dx, dy in group["offsets"]
    ]


def unique_near(point, candidates):
    hits = [i for i, other in enumerate(candidates) if math.dist(point, other) <= RADIUS_MM]
    require(len(hits) == 1, "missing or ambiguous position")
    return hits[0]


def associate(expected, observed, labels, target):
    """Refuse every ambiguous local match, even when a global assignment exists."""
    require(
        1 <= len(expected) == len(observed) == len(labels) <= 3, "incomplete or unsupported count"
    )
    centers = [point for _, point, _ in expected]
    mapping = [unique_near(point, centers) for point in observed]
    require(len(set(mapping)) == len(expected), "nonunique association")
    require(
        all(expected[i][2] == label for i, label in zip(mapping, labels, strict=True)),
        "conflicting cut profiles",
    )
    index = unique_near(target, observed)
    require(mapping[index] == unique_near(target, centers), "target disagreement")
    return mapping, index


def resolve(program, request, obs):
    keys = {"target_xy_mm", "dimension", "from_mm", "to_mm", "affected_cuts", "frame"}
    require(
        type(request) is dict and set(request) == keys and request["frame"] == "world",
        "explicit world target required",
    )
    target = request["target_xy_mm"]
    compound_stock.coordinates(target, 2)
    dimension = request["dimension"]
    require(
        dimension in ("diameter", "depth", "counterbore.diameter", "counterbore.depth"),
        "unsupported dimension",
    )
    expected = nominal(program)
    tokens, positions = cut_recognition.located_regions(obs)
    require(len(tokens) == len(expected), "recapture all cuts")
    spans, midpoint = opposing.measure(obs)
    nominal_spans = [program[key] for key in ("width", "length", "height")]
    require(max(abs(spans - nominal_spans)) <= SPAN_LIMIT_MM, "stock span disagreement")
    require(math.dist(midpoint, program["center"]) <= RADIUS_MM, "stock position disagreement")
    labels = cut_recognition.solve(tokens)[0]
    observed = positions.tolist()
    mapping, index = associate(expected, observed, labels, target)
    name = expected[mapping[index]][0]
    affected = [point for group, point, _ in expected if group == name]
    count = request["affected_cuts"]
    require(type(count) is int and count == len(affected), "confirm linked cut count")
    change = dict(
        field=(f"groups.{name}." if name is not None else "") + dimension,
        from_mm=request["from_mm"],
        to_mm=request["to_mm"],
    )
    evidence = dict(
        request=request,
        camera_sha256=camera_digest(obs),
        radius_mm=RADIUS_MM,
        measured_stock_spans_mm=spans.tolist(),
        measured_midpoint_mm=midpoint.tolist(),
        span_limit_mm=SPAN_LIMIT_MM,
        registration_verified=False,
        dimensions_verified=False,
        selected_observed_xy_mm=observed[index],
        affected_world_xy_mm=affected,
        matches=[
            dict(
                observed_xy_mm=point,
                nominal_xy_mm=expected[i][1],
                group=expected[i][0],
                through=bool(label & 1),
                counterbore=bool(label & 2),
            )
            for point, i, label in zip(observed, mapping, labels, strict=True)
        ],
    )
    return change, evidence
