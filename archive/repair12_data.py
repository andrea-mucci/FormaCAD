"""Synthetic invalid numeric changes. Entire design lengths are held out."""

from decimal import Decimal
from random import Random

from . import repair7, repair12, wording7
from .hybrid_native import graph_digest, require


def cases(train):
    r = Random(12031 if train else 12032)
    for i in range(320 if train else 64):
        n = r.randint(2, 3) if train else r.randint(4, 7)
        pitch = r.choice([30, 32, 34, 36])
        left = -(n - 1) * pitch // 2
        y = r.randint(-6, 6)
        diameter = r.randrange(8, 17, 2)
        pocket = r.randrange(12, 19, 2)
        dy = r.randint(-7, 7)
        h = r.randint(9, 14)
        mode = i % 8
        layout = [("hole", left, y, diameter), ("pocket", left + pitch, y + dy, pocket, 3)]
        if mode == 3:
            layout[1] = ("rectangle", left + pitch, y + dy, pocket, 14)
        for j in range(2, n):
            x = left + j * pitch
            z = "-f1_y" if j % 2 == 0 else r.randint(-7, 7)
            layout.append(
                r.choice(
                    [
                        ("hole", x, z, "f1_diameter"),
                        ("rectangle", x, z, 16, 13),
                        ("boss", x, z, 14, 5),
                        ("pocket", x, z, 14, 4),
                    ]
                )
            )
        q = wording7.reference(layout)
        w, d = -2 * left + 46, r.randrange(64, 83, 2)
        q["parameters"].update(width=w, depth=d, thickness=h)
        if not train:
            # A two-source dependency carries a refused move into a later feature.
            del q["parameters"]["f4_x"]
            q.setdefault("relations", {})["f4_x"] = dict(
                terms=[dict(source="f1_x", scale=0.5), dict(source="f2_x", scale=0.5)],
                offset=2.5 * pitch,
            )
        error = r.randint(0, 6)
        family, key, target = [
            ("edge", "f1_x", -w // 2 + diameter // 2 - error),
            ("linked_y", "f1_y", d // 2 - diameter // 2 + error),
            ("round_collision", "f1_x", left + pitch + r.randint(-2, 2)),
            ("corner_collision", "f1_x", left + pitch + r.randint(-2, 2)),
            ("floor", "f2_recess", h + error),
            ("size", "f1_diameter", -error),
            ("saved_floor", "f2_recess", h - 4 + error),
            ("stock", "thickness", 3 - error),
        ][mode]
        if mode == 6:
            q["edits"] = [dict(thickness=h - 4)]
        step = r.choice([0.5, 1, 2])
        tol = 2 if (i // 8) % 5 == 0 else 18
        yield dict(family=family, request=q, key=key, target=target, step=step, tolerance=tol)


def labels(case):
    q, key, target = [case[k] for k in ("request", "key", "target")]
    require(repair7.verify(q)["ok"], "Expected a valid starting design.")
    require(
        not repair7.verify(repair12.changed(q, key, target))["ok"], "Expected an invalid target."
    )
    step = Decimal(str(case["step"]))
    # Sample across the grid, including both directions and small distances.
    points = list(repair12.grid(q, key, target, step, int(case["tolerance"] / step)))
    r = Random(graph_digest(case))
    points = points[:2] + r.sample(points[2:], min(10, len(points[2:])))
    rows = []
    for _, x, _ in points:
        candidate = repair12.changed(q, key, float(x))
        result = repair7.verify(candidate)
        rows.append(
            dict(
                mm=float(x),
                x=repair12.encode(repair12.margins(candidate)),
                ok=result["ok"],
                stage=result.get("stage", "verified"),
            )
        )
    return dict(case=case, rows=rows)


def diagonal():
    """Stress diagonal contact where planar bounding boxes overestimate overlap."""
    r = Random(12034)
    for i in range(24):
        n = 5 + i % 4
        x = -(n - 1) * 20
        radius = r.randint(5, 10)
        b = r.randint(6, 10)
        y = -12
        fraction = r.choice([0.65, 0.75, 0.85, 0.95])
        if (i // 4) % 2 == 0:
            family = "two circles"
            neighbor = ("hole", x + 40, y + fraction * (radius + b), 2 * b)
            target = x + 40 + r.randint(-2, 2)
        else:
            family = "window corner"
            neighbor = ("rectangle", x + 40, y + b + fraction * radius, 2 * b, 2 * b)
            target = x + 40 - b + r.randint(-1, 1)
        layout = [("hole", x, y, 2 * radius), neighbor, ("boss", x + 80, "-f1_y", "f1_diameter", 5)]
        for j in range(3, n):
            layout.append(
                ("pocket", x + 40 * j, r.randint(-12, 12), r.randint(10, 20), r.randint(2, 6))
            )
        q = wording7.reference(layout)
        q["parameters"].update(width=-2 * x + 50, depth=86, thickness=10)
        yield dict(family=family, request=q, key="f1_x", target=target, step=0.5, tolerance=24)
