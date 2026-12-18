"""Sample a coupled two-stage spur train from direct and reopened geometry.

The intermediate shaft makes one negative turn. A prime grid larger than
every allowed tooth count visits distinct mesh phases for both pairs. Check
the actual cap polygons from the two CAD inspections and move all eleven
solids together at one nonzero witness pose. This is a sampled clearance
screen, with no simulation of contact, loading or manufacturing errors.
"""

from fractions import Fraction
from math import cos, sin, tau

import numpy as np

from .. import compound
from ..spec import literal
from . import compound as fixture
from . import transmission as spur
from ._common import assembly, need
from ._mesh import ALLOCATION, clearance, rotate

SAMPLES = 127
WITNESS = 37


def _turns(sizes, i):
    first, second = sizes
    amount = Fraction(i, SAMPLES)
    return (
        amount * first.driven / first.driver,
        -amount,
        amount * second.driver / second.driven,
    )


def _balance(sizes, turns, i):
    need(turns[1] == -Fraction(i, SAMPLES), "intermediate motion")
    for gear, left, right in zip(sizes, turns[:-1], turns[1:], strict=True):
        need(gear.driver * left + gear.driven * right == 0, "external mesh ratio")


def _spacing(centres, rims, turns):
    """Minimum polygon separation at this pose, clipped at the mesh screen."""
    left, right = (rotate(p, tau * float(t)) for p, t in zip(rims, turns, strict=True))
    ra, rb = (float(np.linalg.norm(p, axis=1).max()) for p in (left, right))
    distance = centres[1] - centres[0]
    need(distance > max(ra, rb), "nested gears")
    gap = clearance(left, right + [distance, 0], ra, rb, distance)
    need(gap > ALLOCATION, "insufficient sampled clearance")
    return gap


def _rotate(body, x, turns):
    return body.rotate((x, 0, 0), (x, 0, 1), 360 * float(turns))


class _Motion:
    def __init__(self, axes, solids):
        # This verifies the actual shaft axes, tooth profiles, bores, keys,
        # pockets and initial interference before any projected motion test.
        self.static = fixture._inspect(axes, solids)
        self.sizes = (axes[0][0].size, axes[2][0].size)
        self.centres = tuple(axis[0].x for axis in axes)
        self.bodies = []
        self.keys = []
        profiles = {}
        for body in solids:
            # One shaft for both intermediate gears. Recover groups separately
            # on STEP import, without assuming shape labels or export order.
            point = body.Center()
            axis = min(range(3), key=lambda k: abs(point.x - self.centres[k]))
            self.bodies.append((axis, body))
            faces = len(body.Faces())
            if faces == 6 or faces > 300:
                stage = int(point.z > axes[0][0].end)
                need(axis in (stage, stage + 1), "stage membership")
                seat = axes[axis][stage if axis == 1 else 0]
                if faces == 6:
                    self.keys.append((axis, seat, body))
                else:
                    cap = spur.Record(body).caps[0][0]
                    profiles[stage, axis] = cap[:, :2] - [seat.x, 0]
        need(len(profiles) == len(self.keys) == 4, "moving seats")
        self.rims = [(profiles[i, i], profiles[i, i + 1]) for i in range(2)]

    def _key(self, seat, moved, expected):
        # A visible fiducial on each wheel seat. The two intermediate
        # key centres must follow the same signed rotation on their shaft.
        r = seat.size.shaft / 2
        angle = tau * float(expected)
        spur.match(
            moved.Center().toTuple(),
            (seat.x - r * sin(angle), r * cos(angle), seat.z + seat.size.face / 2),
            "key tracking",
        )

    def _witness(self):
        angles = _turns(self.sizes, WITNESS)
        moved = {id(body): _rotate(body, self.centres[k], angles[k]) for k, body in self.bodies}
        for k, seat, key in self.keys:
            self._key(seat, moved[id(key)], angles[k])
        need(len(moved) == 11, "witness solids")
        return fixture._interference(list(moved.values()))

    def inspect(self):
        minima = [float("inf"), float("inf")]
        for i in range(SAMPLES):
            turns = _turns(self.sizes, i)
            _balance(self.sizes, turns, i)
            for k, rims in enumerate(self.rims):
                gap = _spacing(self.centres[k : k + 2], rims, turns[k : k + 2])
                minima[k] = min(minima[k], gap)
        witness = self._witness()
        return dict(
            static=self.static,
            poses=SAMPLES,
            mesh_tests=2 * SAMPLES,
            min_sampled_tooth_gaps_mm=minima,
            witness_turns=[str(t) for t in _turns(self.sizes, WITNESS)],
            witness_keys=4,
            witness=witness,
        )


def _run(stages, separation_mm, closed, inspect):
    view = compound.review(stages, closed=closed)
    need(view["question"] is None, "incomplete assignment")
    need(type(separation_mm) is str, "axial separation")
    separation = literal(separation_mm)
    need(1 <= Fraction(separation) <= 20, "axial separation range")
    try:
        axes = fixture._layout(view, float(separation))
        direct, step = assembly(axes, fixture._build(axes), inspect)
        for record in (direct, step):
            start, _, end = map(Fraction, record["witness_turns"])
            need(end / start == Fraction(view["output_per_input_turn"]), "worksheet ratio")
        spur.match(
            direct["min_sampled_tooth_gaps_mm"],
            step["min_sampled_tooth_gaps_mm"],
            "STEP gap drift",
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("unverified compound motion") from exc
    return dict(
        approved=False,
        limits="Sampled polygon clearances and one moved solid pose. No load or continuous test.",
        revision=view["revision"],
        separation_mm=separation,
        output_per_input_turn=view["output_per_input_turn"],
        direct=direct,
        step=step,
    )


def check(stages, *, separation_mm, closed=False):
    """Require the same fully specified stages and separation as compound.check."""
    return _run(stages, separation_mm, closed, lambda axes, bodies: _Motion(axes, bodies).inspect())
