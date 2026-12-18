"""Opt-in worksheet for two ordered external spur meshes on three shafts.

Pass a list of exactly two stages to review() or Session.start(). Example stage::

    dict(gears={"Blue": 20, "Coral": 30}, intermediate=None,
         dimensions=dict(module="2", face="shaft", shaft="14",
                         key="module*2", gap="0.08", backlash="gap+0.14"))

Each stage has its own six FCL length expressions in mm. The gap is total
clearance across the bore diameter and across the keyway width. Gear names
match [A-Za-z][A-Za-z0-9_-]{0,31} and are unique ignoring case. Counts are
integers. Use an exact name for the member keyed to the intermediate shaft,
or None to request that choice. With closed=True
the caller confirms exactly these two stages, in power-flow order, joined
only by that shared shaft. Invalid or incompatible inputs raise ValueError.
"""

import json
import re
import secrets
from dataclasses import dataclass, replace
from fractions import Fraction

from . import geometry
from .spec import FIELDS, Design, digest, expr, require
from .transmission import FAMILY, ROLES

_LENGTHS = tuple(k for k in FIELDS[FAMILY] if k not in ROLES)
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")


def _record(value, fields):
    require(type(value) is dict and len(value) == len(fields))
    require(all(type(k) is str for k in value) and value.keys() == set(fields))


@dataclass(frozen=True, slots=True)
class _Stage:
    gears: tuple[tuple[str, int], ...]
    dimensions: tuple[tuple[str, str], ...]
    intermediate: str | None

    @classmethod
    def read(cls, row):
        _record(row, ("gears", "dimensions", "intermediate"))
        gears, dims, member = row["gears"], row["dimensions"], row["intermediate"]
        require(type(gears) is dict and len(gears) == 2)
        for name, count in gears.items():
            require(type(name) is str and _NAME.fullmatch(name))
            require(type(count) is int and 0 < count < 10**6)
        require(member is None or (type(member) is str and member in gears))
        _record(dims, _LENGTHS)
        require(all(type(s) is str and 0 < len(s) <= 32 for s in dims.values()))
        return cls(tuple(gears.items()), tuple((k, dims[k]) for k in _LENGTHS), member)

    def _nominal(self, driver, driven):
        values = {k: expr(k, s) for k, s in self.dimensions}
        values.update(driver=str(driver), driven=str(driven))
        design = Design(FAMILY, tuple((k, values[k]) for k in FIELDS[FAMILY]))
        report = geometry.inspect_design(design)
        derived = report["derived"]
        common = dict(
            resolved_mm={k: report["inputs"][k]["value"] for k in _LENGTHS},
            fit_mm={k: derived[k]["value"] for k in ("bore", "keyway_width", "radial_clearance")},
            centre_distance_mm=derived["centre_distance"]["value"],
        )
        return common, derived["output_per_input_turn"]["value"]

    def render(self, number):
        gears = dict(self.gears)
        if self.intermediate is None:
            # Offer both choices only after checking that the visible
            # nominal values are valid and identical for either orientation.
            a, b = gears.values()
            common, _ = self._nominal(a, b)
            reverse, _ = self._nominal(b, a)
            require(common == reverse)
            driver = driven = ratio = None
        else:
            member = self.intermediate
            other = next(k for k in gears if k != member)
            driver, driven = (other, member) if number == 1 else (member, other)
            common, ratio = self._nominal(gears[driver], gears[driven])
        return dict(
            stage=number,
            gears=gears,
            dimensions=dict(self.dimensions),
            intermediate=self.intermediate,
            driver=driver,
            driven=driven,
            output_per_input_turn=ratio,
            **common,
        )


def _read(stages, closed):
    require(closed is True and type(stages) is list and len(stages) == 2)
    pairs = tuple(_Stage.read(row) for row in stages)
    require(len({k.lower() for pair in pairs for k, _ in pair.gears}) == 4)
    return pairs


def _render(pairs):
    rows = [stage.render(i) for i, stage in enumerate(pairs, 1)]
    first, second = (row["resolved_mm"] for row in rows)
    # inspect_design emits canonical, exact strings, even for linked terms.
    for field in ("shaft", "key"):
        if first[field] != second[field]:
            raise ValueError(f"Intermediate shaft requires matching {field} dimensions")
    question = ratio = None
    for row in rows:
        if row["intermediate"] is None:
            number = row["stage"]
            a, b = row["gears"]
            question = dict(
                stage=number,
                field=f"stage{number}.intermediate",
                options=[a, b],
                prompt=f"Which stage {number} gear is keyed to the intermediate shaft, {a} or {b}?",
            )
            break
    else:
        left, right = (Fraction(row["output_per_input_turn"]) for row in rows)
        ratio = geometry._exact(left * right)
    return dict(
        status="review only",
        approved=False,
        revision=digest("compound\0" + json.dumps(rows, sort_keys=True)),
        scope="Two ordered external gear pairs on three shafts with one shared keyed shaft.",
        limits="No combined solid, axial layout or interference check. " + geometry.LIMITS,
        stages=rows,
        common_shaft=dict(
            diameter_mm=first["shaft"],
            key_width_mm=first["key"],
            gears=[row["intermediate"] for row in rows],
        ),
        output_per_input_turn=ratio,
        question=question,
    )


def review(stages, *, closed=False):
    """Stateless nominal review. A question here carries no reply token."""
    return _render(_read(stages, closed))


class Session:
    """One user at a time. Every reply attempt or new start voids the old token."""

    def __init__(self):
        self._pending = None

    def _publish(self, pairs):
        view = _render(pairs)
        if q := view["question"]:
            token = q["token"] = secrets.token_urlsafe(24)
            self._pending = (pairs, q["stage"], token, view["revision"])
        return view

    def start(self, stages, *, closed=False):
        self._pending = None
        return self._publish(_read(stages, closed))

    def reply(self, answer):
        """Pass the token, field, worksheet revision and exact gear name as value."""
        state, self._pending = self._pending, None
        require(state is not None)
        pairs, number, token, revision = state
        _record(answer, ("token", "field", "revision", "value"))
        require(all(type(s) is str for s in answer.values()))
        require(answer["token"] == token and answer["revision"] == revision)
        require(answer["field"] == f"stage{number}.intermediate")
        target = pairs[number - 1]
        require(target.intermediate is None and answer["value"] in dict(target.gears))
        updated = replace(target, intermediate=answer["value"])
        return self._publish(pairs[: number - 1] + (updated,) + pairs[number:])
