"""Recount paired T1 reconstruction, demand for second scans and verifier risk."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from formacad.kernel.axial_program import require
from scripts import report_replication as prior, selective_panel
from scripts.report_aperture import ratio, table

SEEDS = prior.SEEDS["T1"]
ARMS = ("native", "previous", "selective", "blanket")
MAIN = ("native", "selective")
MODES = ("guard", "reliable")
TYPES = ("step", "pocket", "flat/point", "through", "slot")
OUTCOMES = {
    "exact": "n",
    "complete": "n",
    "small_exact": "small",
    "right": "openings",
    **{kind: kind + "_n" for kind in TYPES},
}
LABELS = ("Exact", "Complete", "Exact <8 px", "Type 4–8 px", *TYPES)
RAYS = 64 * 64 * 2
CHANGES = ("complete", "step", "pocket")


def _arms(panel):
    return ARMS if panel == "test" else MAIN


def _features(arm, counts):
    bins = prior._sizes(arm["openings"], counts)
    types = arm["types"]
    require(set(types) <= set(TYPES), "unknown opening type")
    for kind in TYPES:
        right, n = types.get(kind, (0, 0))
        require(
            type(n) is int and type(right) is int and 0 <= right <= n,
            "invalid type counts",
        )
        counts[kind] = right
        counts[kind + "_n"] = n
    families = tuple(counts[k + "_n"] for k in TYPES)
    require(
        sum(families) == counts["openings"] and sum(counts[k] for k in TYPES) == counts["right"],
        "family counts disagree with reference bins",
    )
    return bins, families


def _routes(arm, counts, failure):
    surface = arm["geometry_v3"]
    if surface is None:
        require(failure or not any(arm["verified"].values()), "ungraded verified draft")
    wrong = surface is None or not prior._bit(surface)
    for mode in MODES:
        passed = prior._bit(arm["verified"][mode])
        returned = prior._bit(arm["returned"][mode])
        require(
            returned <= passed and not (failure == "interrupted" and passed), "invalid decision"
        )
        counts[mode + "_verified"] = passed
        counts[mode + "_verified_complete"] = passed * counts["complete"]
        counts[mode + "_verified_wrong"] = passed * wrong
        counts[mode + "_returned"] = returned
        counts[mode + "_typed"] = returned * counts["complete"]
        counts[mode + "_wrong"] = returned * wrong
        counts[mode + "_missed"] = returned * (1 - wrong) * (1 - counts["complete"])
    require(
        counts["reliable_verified"] <= counts["guard_verified"]
        and counts["reliable_returned"] == counts["guard_returned"] * counts["reliable_verified"],
        "invalid veto decision",
    )


def _case(row):
    name = row["panel"]
    require(set(row["arms"]) == set(_arms(name)), "incomplete policy comparison")
    windows, selected = row["windows"], row["selected"]
    require(
        type(windows) is int and type(selected) is int and 0 <= selected <= min(1, windows),
        "invalid rescan budget",
    )
    common = Counter(
        n=1,
        windows=windows,
        selected=selected,
        eligible=int(windows > 0),
        raw_failed=int(bool(row["raw_failure"])),
        failed=int(bool(row["failure"])),
        interrupted=int(row["failure"] == "interrupted"),
    )
    scope = name in prior.SCOPE
    if scope:
        index, _ = selective_panel.scope_key(name, row["index"])
        require(row["group"] == prior.SCOPE[name][index // 20], "mislabelled unsupported shape")
    for key in ("executable", "raw_exact", "continuous"):
        common[key] = prior._bit(row[key])
    require(common["raw_exact"] <= common["executable"], "invalid raw grade")

    signatures = set()
    outcomes = {}
    for key in _arms(name):
        arm = row["arms"][key]
        c = common.copy()
        c["arm_failed"] = int(bool(arm["failure"]))
        c["exact"] = prior._bit(arm["exact"])
        c["complete"] = prior._bit(arm["complete"])
        require(c["complete"] <= c["exact"], "invalid final grade")
        if scope:
            require(not (c["exact"] or arm["types"] or arm["openings"]), "typed scope grade")
            signatures.add(row["group"])
        else:
            signatures.add(_features(arm, c))
        _routes(arm, c, arm["failure"] or row["failure"])
        outcomes[key] = c
    require(len(signatures) == 1, "misaligned arm references")
    candidate = outcomes["selective"]
    for other, control in outcomes.items():
        if other == "selective":
            continue
        if (
            not selected
            and (other != "blanket" or windows == 0)
            and not (common["failed"] or candidate["arm_failed"] or control["arm_failed"])
        ):
            require(candidate == control, "changed outcome without a rescan")
        for metric in CHANGES:
            change = candidate[metric] - control[metric]
            control[metric + "_gained"] = max(change, 0)
            control[metric + "_lost"] = max(-change, 0)
    return outcomes, signatures.pop()


def _paired(designs, arms, draws, scope):
    """Sample designs with replacement, keeping every policy and T1 seed together."""
    routes = {
        (mode, key): (
            mode + "_" + num,
            den if den in ("n", "complete") else mode + "_" + den,
        )
        for mode in MODES
        for key, (num, den) in prior.ROUTES.items()
        if not (scope and key in ("typed", "verified_complete"))
    }
    metrics = dict(routes)
    if not scope:
        metrics.update({k: (k, d) for k, d in OUTCOMES.items()})
    fields = sorted({k for pair in metrics.values() for k in pair})
    n = len(designs)
    values = np.array([[[row[k][f] for f in fields] for k in arms] for row in designs], dtype=float)
    # Multiplicity matrices avoid a large (draws, designs, arms, fields) array.
    rng = np.random.default_rng(64)
    totals = np.empty((1 + draws, len(arms), len(fields)))
    totals[0] = values.sum(axis=0)
    for start in range(1, draws + 1, 64):
        batch = totals[start : start + 64]
        ids = rng.integers(n, size=(len(batch), n))
        weights = np.array([np.bincount(idx, minlength=n) for idx in ids], dtype=float)
        batch[:] = (weights @ values.reshape(n, -1)).reshape(batch.shape)
    counts = dict(zip(fields, totals.transpose(2, 1, 0), strict=True))
    rates = {}
    for key, (num, den) in metrics.items():
        result = np.full_like(counts[num], np.nan)
        np.divide(counts[num], counts[den], out=result, where=counts[den] > 0)
        for arm, series in zip(arms, result, strict=True):
            rates[arm, key] = series

    comparisons = {}
    if not scope:
        for other in arms:
            if other != "selective":
                comparisons[other] = {
                    k: prior._interval(rates["selective", k] - rates[other, k]) for k in OUTCOMES
                }
    for before, after in (
        (("native", "guard"), ("native", "reliable")),
        (("selective", "guard"), ("selective", "reliable")),
        (("native", "reliable"), ("selective", "reliable")),
        (("native", "guard"), ("selective", "reliable")),
    ):
        a, mode_a = before
        b, mode_b = after
        comparisons[before, after] = {
            k: prior._interval(rates[b, (mode_b, k)] - rates[a, (mode_a, k)])
            for m, k in routes
            if m == mode_b
        }
    return comparisons


def _panel(name, cases, size, draws):
    require(len(cases) == size * len(SEEDS), "incomplete three-seed panel")
    arms = _arms(name)
    seeds = {s: {k: Counter() for k in arms} for s in SEEDS}
    total = {k: Counter() for k in arms}
    classes = defaultdict(Counter)
    paired = []
    for i in range(size):
        references = {cases[i, s][1] for s in SEEDS}
        require(len(references) == 1, "misaligned seed references")
        reference = references.pop()
        counts = {k: Counter() for k in arms}
        for seed in SEEDS:
            case = cases[i, seed][0]
            for k, c in case.items():
                seeds[seed][k].update(c)
                counts[k].update(c)
        for k, c in counts.items():
            total[k].update(c)
            if name in prior.SCOPE:
                classes[reference, k].update(c)
                if name == "mouth" and i < 160:
                    classes["first 160", k].update(c)
        paired.append(counts)
    return dict(
        seeds=seeds,
        total=total,
        classes=classes,
        delta=_paired(paired, arms, draws, name in prior.SCOPE),
    )


def summarize(rows, sizes, *, draws=5000):
    """Require one checked attempt for every seed, panel and design. Include all failures."""
    require(type(draws) is int and draws > 0, "invalid bootstrap size")
    require(
        set(sizes) == set(prior.PANELS) and all(type(n) is int and n > 0 for n in sizes.values()),
        "invalid panel plan",
    )
    data = {k: {} for k in prior.PANELS}
    for row in rows:
        name, i, seed = row["panel"], row["index"], row["seed"]
        require(
            name in data
            and type(i) is int
            and 0 <= i < sizes[name]
            and type(seed) is int
            and seed in SEEDS,
            "unexpected panel, design or seed",
        )
        require((i, seed) not in data[name], "duplicate design and seed")
        data[name][i, seed] = _case(row)
    panels = {k: _panel(k, data[k], sizes[k], draws) for k in data}
    return dict(draws=draws, panels=panels)


def _test_rows(test):
    yield from test["seeds"].items()
    yield "pooled", test["total"]


def _programs(panels):
    test = panels["test"]
    results, changes = [], []
    for label, totals in _test_rows(test):
        for arm, c in totals.items():
            results.append([label, arm, *(ratio(c[k], c[d]) for k, d in OUTCOMES.items())])
    for other in ("native", "previous", "blanket"):
        delta = test["delta"][other]
        c = test["total"][other]
        transitions = [f"{c[k + '_gained']}/{c[k + '_lost']}" for k in CHANGES]
        changes.append([other, *transitions, *(prior._delta(delta[k]) for k in OUTCOMES)])
    shifts = []
    for name in prior.SHIFT:
        p = panels[name]
        c = p["total"]["native"]
        shifts.append(
            [
                name,
                ratio(c["continuous"], c["n"]),
                *(ratio(a["complete"], a["n"]) for a in p["total"].values()),
                prior._delta(p["delta"]["native"]["complete"]),
            ]
        )
    raw = []
    for label, totals in _test_rows(test):
        c = totals["native"]
        raw.append(
            [label, *(ratio(c[k], c["n"]) for k in ("executable", "raw_exact", "continuous"))]
        )
    return [
        *table(["T1", "Raw executable", "Raw exact", "Continuous complete"], raw),
        "All exact and complete scores below follow fitting and edits. "
        "Small exactness uses designs with any opening under 8 native pixels. "
        "Type and family rates cover all reference operations in [4, 8) px, including misses.",
        "",
        *table(["T1", "Arm", *LABELS], results),
        "Changes are selective minus the named comparison. The first three count columns "
        "sum gains / losses per attempt in complete designs and correctly typed small steps "
        "and pockets. Within an attempt simultaneous type gains and losses in a family cancel. "
        "The remaining columns show paired differences in percentage points.",
        "",
        *table(["Comparison", *(k + " +/−" for k in CHANGES), *LABELS], changes),
        "Each shift uses the same designs as the ordinary capture row.",
        "",
        *table(
            ["Capture", "Continuous complete", "Native complete", "Selective complete", "Δ (pp)"],
            shifts,
        ),
    ]


def _budget(panels):
    rows = []
    for name, p in panels.items():
        labels = _test_rows(p) if name == "test" else [("", p["total"])]
        for label, totals in labels:
            c = totals["native"]
            count, selected = c["windows"], c["selected"]
            rows.append(
                [
                    f"{name} {label}".strip(),
                    ratio(c["eligible"], c["n"]),
                    ratio(selected, c["n"]),
                    ratio(count - selected, count),
                    f"{RAYS * selected:,}",
                ]
            )
    return [
        "A selective request adds one 64 × 64 window on each of two faces, or 8,192 nominal rays. "
        "Eligibility here means at least one fitted window. Savings use all available windows "
        "as denominator. Only the test panel runs the blanket control.",
        "",
        *table(
            [
                "Panel",
                "Eligible / attempts",
                "Requests / attempts",
                "Windows saved / all",
                "Rays requested",
            ],
            rows,
        ),
    ]


def _reliability(panels):
    results, changes = [], []
    for name, p in panels.items():
        scope = name in prior.SCOPE
        for arm, c in p["total"].items():
            for mode in MODES:
                missed = "—" if scope else c[mode + "_missed"]
                results.append([name, arm, mode, *prior._rates(c, mode, scope), missed])
        for pair, delta in p["delta"].items():
            if isinstance(pair, tuple):
                label = " → ".join(" ".join(side) for side in pair)
                changes.append(
                    [
                        name,
                        label,
                        *(prior._delta(delta[k]) if k in delta else "—" for k in prior.ROUTES),
                    ]
                )
    return [
        "Wrong means a failed sampled surface check. Typed means a complete program. "
        "The last column counts returned surface passes that still failed typed completion. "
        "The mouth and near panels have no typed reference.",
        "",
        *table(["Panel", "Arm", "Rule", *prior.HEADERS, "Pass but incomplete"], results),
        "Paired changes follow the arrow, in percentage points. Changing only the rule "
        "holds the edited draft fixed.",
        "",
        *table(["Panel", "Change", *prior.HEADERS], changes),
    ]


def _scope(panels):
    def risk(c, mode):
        return f"{c[mode + '_wrong']}/{c[mode + '_returned']}/{c['n']}"

    seeds, groups = [], []
    for seed, totals in panels["test"]["seeds"].items():
        for arm in MAIN:
            for mode in MODES:
                scopes = [risk(panels[name]["seeds"][seed][arm], mode) for name in prior.SCOPE]
                seeds.append([seed, arm, mode, *prior._rates(totals[arm], mode, False), *scopes])
    for name, labels in prior.SCOPE.items():
        counts = panels[name]["classes"]
        if name == "mouth":
            labels = ("first 160", *labels)
        for label in labels:
            if (label, "native") in counts:
                groups.append(
                    [name, label, *(risk(counts[label, k], m) for k in MAIN for m in MODES)]
                )
    return [
        "The first table gives test rates by seed. The last two columns and the class table "
        "give wrong returns / returns / attempts. The first 160 mouths form the balanced "
        "subset of the enriched mouth panel and overlap the class counts.",
        "",
        *table(["T1", "Arm", "Rule", *prior.HEADERS, *prior.SCOPE], seeds),
        *table(["Panel", "Class", *(f"{k} {m}" for k in MAIN for m in MODES)], groups),
    ]


def _errors(panels):
    rows = []
    for name, panel in panels.items():
        totals = panel["total"]
        c = totals["native"]
        rows.append(
            [
                name,
                c["n"],
                c["raw_failed"],
                c["failed"],
                c["interrupted"],
                *(totals[k]["arm_failed"] if k in totals else "—" for k in ARMS),
            ]
        )
    return [
        "Attempt counts cover all three seeds. Failure counts can overlap. Interruptions "
        "are a subset of shared failures. No attempt is dropped.",
        "",
        *table(
            [
                "Panel",
                "Attempts",
                "Raw grading",
                "Shared",
                "Interrupted",
                "V2 native",
                "V4 targeted",
                "V5 targeted",
                "V5 all windows",
            ],
            rows,
        ),
    ]


def markdown(summary):
    panels = summary["panels"]
    return "\n".join(
        [
            "### Paired reconstruction",
            "",
            "Native uses V2. Previous and selective use V4 and V5 on the same requested window, "
            "respectively. Blanket uses V5 on every fitted window. "
            f"Intervals use {summary['draws']:,} paired design bootstrap draws per panel, seed 64. "
            "Each draw keeps all three T1 seeds and all arms together and recomputes pooled ratios. "
            "The 95% percentile intervals are pointwise with weights fixed. A dash marks an "
            "unavailable measure. Any draw with an undefined rate suppresses the interval. "
            "A constant bootstrap result cannot exclude rare events.",
            "",
            *_programs(panels),
            "### Demand for second scans",
            "",
            *_budget(panels),
            "### Return reliability",
            "",
            *_reliability(panels),
            "### Reliability by seed and unsupported class",
            "",
            *_scope(panels),
            "### Failure counts",
            "",
            *_errors(panels),
        ]
    )


def render(rows):
    return markdown(summarize(rows, selective_panel.SIZE))


if __name__ == "__main__":
    from scripts.selective_study import rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(render(rows(parser.parse_args().root)))
