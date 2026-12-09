"""Fixed Gen-58 denominators, development decisions and confirmation targets."""

from collections import Counter
from fractions import Fraction

from formacad.eval.readability import bucket, BINS
from formacad.kernel import program
from formacad.kernel.axial_program import require

ARMS = ("A8", "A16", "AR")
SEEDS = (5801, 5802, 5803)
SIZES = ("<8", "8-16", "16-32", "32+")


def rims(code):
    return sorted(row[:2] for row in code if row[0] in program.EDGES)


def cuts(code):
    return [row for row in code if row[0] in program.CUTS]


def size(row, pitch):
    # Opening span on the entry face, independent of the draft or its count.
    width = (
        row[6]
        if row[0] in ("counterbore", "countersink")
        else max(row[4:6])
        if row[0] in ("slot", "pocket")
        else row[4]
    )
    return SIZES[sum(width / pitch >= edge for edge in (8, 16, 32))]


def features(truth, draft, pitch):
    if truth is None:
        return {}
    actual, predicted = cuts(truth), cuts(draft or [])
    result = dict(
        count=int(bool(draft) and len(actual) == len(predicted)),
        rim=int(bool(draft) and rims(truth) == rims(draft)),
    )
    if len(actual) == 1:
        row = actual[0]
        right = int(len(predicted) == 1 and predicted[0][0] == row[0])
        for name in ("type", row[0], size(row, pitch)):
            result[name] = right
            result[name + "_n"] = 1
    return result


def summarize(rows, stage="raw"):
    totals = {}
    for row in rows:
        score = row[stage]
        values = Counter(n=1)
        values.update(
            {
                k: int(score.get(k, 0))
                for k in ("executable", "exact", "complete", "geometry", "geometry3", "returned")
            }
        )
        values.update(score.get("features", {}))
        for k in ("geometry", "geometry3", "complete"):
            values["returned_" + k] = values["returned"] * values[k]
        values["wrong"] = values["returned"] - values["returned_geometry"]
        keys = [row["panel"], row["panel"] + "/" + bucket(row["cuts"])]
        if row["group"]:
            keys.append(row["panel"] + "/" + row["group"])
        for key in keys:
            totals.setdefault(key, Counter()).update(values)
    return {k: dict(v) for k, v in totals.items()}


def rate(row, key, den="n"):
    return Fraction(row.get(key, 0), row[den]) if row.get(den, 0) else Fraction(0)


def gap(stats, split):
    return rate(stats["train"], "exact") - rate(stats[split], "exact")


def check_dev(stats):
    for part in ("train", "dev"):
        require(
            stats[part]["n"] == 1000 == sum(stats[part + "/" + k]["n"] for k in BINS),
            "incomplete comparison",
        )
        require(stats[part].get("type_n") == stats[part + "/1"]["n"], "missing type attempts")


def winner(short):
    require(set(short) == set(ARMS), "missing arm")
    for stats in short.values():
        check_dev(stats)
    exact = {a: rate(short[a]["dev/1"], "exact") for a in ARMS}
    eligible = [a for a in ARMS if max(exact.values()) - exact[a] <= Fraction(2, 100)]
    return max(eligible, key=lambda a: rate(short[a]["dev"], "<8", "<8_n"))


def select(short, long, long_arm):
    arm = winner(short)
    require(arm == long_arm, "wrong extended arm")
    check_dev(long)
    extend = rate(long["dev"], "exact") - rate(short[arm]["dev"], "exact") >= Fraction(4, 100)
    chosen = long if extend else short[arm]
    merge = all(
        rate(s["dev"], "type", "type_n") < Fraction(85, 100) for s in [*short.values(), long]
    )
    return dict(
        arm=arm,
        presentations=2400000 if extend else 600000,
        count=192000 if gap(chosen, "dev") > Fraction(1, 10) else 96000,
        merged=merge,
    )


def gates(raw, fitted, sanity, dimensions):
    t = raw["test"]
    f = fitted["test"]
    require(t["n"] == f["n"] == 2000 and raw["train"]["n"] == 1000, "missing cases")
    require(all(fitted[k]["n"] == 264 for k in ("extra", "novel")), "missing audit cases")
    return dict(
        G1=bool(sanity),
        G2=[
            rate(raw["test/" + b], "exact") >= Fraction(n, 100)
            for b, n in zip(BINS, (90, 70, 45, 25), strict=True)
        ],
        G3=[
            rate(t, "type", "type_n") >= Fraction(9, 10),
            rate(t, "<8", "<8_n") >= Fraction(8, 10),
            rate(t, "rim") >= Fraction(95, 100),
        ],
        G4=[rate(f, "complete") >= Fraction(2, 5), dimensions >= 400],
        G5=[
            rate(f, "returned_geometry", "returned") >= Fraction(9, 10),
            rate(f, "returned_complete", "returned") >= Fraction(3, 4),
            rate(f, "returned") >= Fraction(3, 10),
            *(rate(fitted[k], "wrong") <= Fraction(2, 100) for k in ("extra", "novel")),
        ],
        G6=abs(gap(raw, "test")) <= Fraction(5, 100),
    )
