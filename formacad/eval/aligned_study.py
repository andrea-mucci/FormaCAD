"""Fixed Gen-59 decision rules. All rates count failures in their original strata."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby
import math

from formacad.eval.detail_study import BINS, bucket, rate
from formacad.kernel.axial_program import require

SEEDS = (5901, 5902, 5903)
ARMS = ("P2", "P3", "P2+DN")
CLASSES = ("return", "questions", "refuse")
FIELDS = ("executable", "exact", "complete", "geometry", "geometry3", "geometry_v3")


def decision(verified, unresolved):
    return ("questions" if unresolved else "return") if verified else "refuse"


def aggregate(rows, stage):
    counts = defaultdict(Counter)
    for row in rows:
        score = row[stage]
        panel = row["panel"]
        label = score.get("decision", "refuse")
        require(label in CLASSES, "unknown decision")
        values = Counter(n=1)
        values.update({k: int(score.get(k, 0)) for k in FIELDS})
        values.update(score.get("features", {}))
        values["repaired"] = int(row.get("fit", {}).get("repaired", False))
        values["returned"] = int(label == "return")
        for k in FIELDS:
            values["returned_" + k] = values["returned"] * values[k]
        values["wrong"] = values["returned"] - values["returned_geometry_v3"]
        keys = [panel, panel + "/" + bucket(row["cuts"]), panel + "/" + label]
        if row.get("group"):
            keys.append(panel + "/group/" + row["group"])
        for key in keys:
            counts[key].update(values)
    return {k: dict(v) for k, v in counts.items()}


def curve(rows, stage="final", include_questions=False):
    """Sweep worst held discrepancy among verified cases. Equal scores enter together."""
    rows = list(rows)
    allowed = {"return", "questions"} if include_questions else {"return"}
    eligible = [r[stage] for r in rows if r[stage]["decision"] in allowed]

    def key(s):
        return s["threshold"]

    n = complete = geo = 0
    yield dict(threshold=None, n=0, total=len(rows), complete=0, geometry_v3=0)
    for threshold, group in groupby(sorted(eligible, key=key), key):
        require(math.isfinite(threshold), "invalid threshold")
        for score in group:
            n += 1
            complete += score.get("complete", 0)
            geo += score.get("geometry_v3", 0)
        yield dict(threshold=threshold, n=n, total=len(rows), complete=complete, geometry_v3=geo)


def development(stats):
    for p in ("dev", "train"):
        require(
            stats[p]["n"] == 1000 == sum(stats[p + "/" + k]["n"] for k in BINS),
            "incomplete development",
        )
    require(
        stats["dev"]["type_n"] == stats["dev/1"]["n"] and stats["dev"]["<8_n"] > 0,
        "missing size strata",
    )


def choose(short, cost, drop_p3=False):
    arms = set(ARMS) - ({"P3"} if drop_p3 else set())
    require(set(short) == set(cost) == arms, "missing comparison")
    for arm, s in short.items():
        development(s)
        require(math.isfinite(cost[arm]) and cost[arm] > 0, "invalid time")
    if max(s["dev"]["exact"] for s in short.values()) < 444:
        return "AR"
    exact = {a: rate(s["dev/1"], "exact") for a, s in short.items()}
    near = [a for a in arms if max(exact.values()) - exact[a] <= Fraction(2, 100)]
    return min(near, key=lambda a: (-rate(short[a]["dev"], "<8", "<8_n"), cost[a], a))


def loss_fall(history, steps):
    """Compare step-weighted mean losses in the two halves of the final tenth."""
    require(history[-1]["step"] == steps, "unfinished training")
    sums = [0.0, 0.0]
    previous = 0
    for event in history:
        end = event["step"]
        require(end > previous and math.isfinite(event["loss"]), "bad loss log")
        for j in (0, 1):
            width = max(0, min(end, steps * (19 + j) / 20) - max(previous, steps * (18 + j) / 20))
            sums[j] += width * event["loss"]
        previous = end
    require(sums[0] > 0, "missing loss")
    return 1 - sums[1] / sums[0]


def schedule(small, large, fall, extended=None):
    for s in (small, large):
        development(s)
    count = 96000 if small["dev"]["exact"] > large["dev"]["exact"] else 192000
    eligible = abs(large["train"]["exact"] - large["dev"]["exact"]) < 50 and fall > 0.03
    use = False
    if extended is not None:
        require(eligible, "extension outside rule")
        development(extended)
        use = extended["dev"]["exact"] >= max(small["dev"]["exact"], large["dev"]["exact"]) + 30
    return dict(count=count, eligible=eligible, presentations=4800000 if use else 2400000)


def targets(raw, final, controls, dimensions, dimension_n=500):
    require(dimension_n >= 500, "incomplete dimension control")
    t, f = raw["test"], final["test"]
    require(t["n"] == f["n"] == 2000 and raw["train"]["n"] == 1000, "missing attempts")
    require(sum(raw["test/" + k]["n"] for k in BINS) == 2000, "missing strata")
    require(
        all(
            final[k]["n"] == n
            for k, n in [("extra", 264), ("novel", 264), ("scope", 160), ("held", 320)]
        ),
        "missing panels",
    )

    def meets(row, k, p, den="n"):
        return bool(row.get(den)) and rate(row, k, den) >= Fraction(p, 100)

    return dict(
        H1=bool(controls),
        H2=[
            meets(raw["test/" + k], "exact", p) for k, p in zip(BINS, (93, 72, 50, 30), strict=True)
        ],
        H3=[meets(f, "type", 85, "type_n"), meets(f, "<8", 70, "<8_n"), meets(f, "rim", 93)],
        H4=[
            meets(f, "complete", 35),
            meets(f, "complete", 70, "exact"),
            4 * dimensions >= 3 * dimension_n,
        ],
        H5=[
            meets(f, "returned_complete", 75, "returned"),
            meets(f, "returned", 25),
            *(rate(final[k], "wrong") <= Fraction(2, 100) for k in ("extra", "novel", "scope")),
        ],
        H6=abs(rate(raw["train"], "exact") - rate(t, "exact")) <= Fraction(5, 100),
        H7=meets(t, "executable", 98),
    )
