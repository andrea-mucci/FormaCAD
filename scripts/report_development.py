"""Render only aggregate Gen-62 development evidence and pre-lock diagnostics."""

import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from formacad.inspect import scan_screen
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist
from scripts import check_readability as common, numeric_gates, specialist_panel, specialist_study
from scripts.report_aperture import BINS, flag, ratio, table
from scripts.report_specialist import FAMILIES as CUT_FAMILIES

FAMILIES = numeric_gates.FAMILIES


def _numeric(pools):
    rows = []
    for family, pool in pools.items():
        for step in numeric_gates.FIELDS:
            r = pool["steps"][step]
            rows.append(
                [
                    family,
                    step,
                    f"{r['n']}/{r.get('unpaired', 0)}",
                    f"{r['fixed']}/{r['broke']}",
                    f"{r['p']:.4g}",
                    f"{r['before']} → {r['after']} ({r['after'] - r['before']:+d})",
                    f"{pool['failures']}/{pool['n']}",
                    "on" if step in pool["enabled"] else "off",
                ]
            )
    return [
        "### B6 · Independent numeric steps",
        "",
        "Each trial starts at the same continuous fit. Field fixes and breaks cross the 1° yaw "
        "or 1 mm dimension error limit. Every attempt stays in the completion denominator.",
        "",
        *table(
            [
                "Base",
                "Step",
                "Paired / unmatched fields",
                "Fixed / broke",
                "One-sided p",
                "Complete before → after",
                "Failed / attempts",
                "Gate",
            ],
            rows,
        ),
    ]


def _probe(probe):
    variants = ("V1", "V2", "V3") if "V3" in probe else ("V1", "V2")
    require(probe["selected"] in variants, "selected probe unavailable")
    runs = [probe[name] for name in variants]
    require(probe["attempts"] == 4000, "incomplete probe")
    labels = opening_specialist.CLASSES
    network = probe["V1"]["confusion"]["network"]
    require(
        all(tuple(r["classes"]) == labels and r["confusion"]["network"] == network for r in runs),
        "inconsistent control predictions",
    )

    def matched(key):
        counts = [Counter(r["bins"].get(key, {})) for r in runs]
        require(len({(v["n"], v["network"]) for v in counts}) == 1, "different matched subsets")
        return counts[0]["network"], *(v["specialist"] for v in counts), counts[0]["n"]

    goals = []
    for key, threshold in (("all/4-8", 82), ("step/4-8", 70)):
        base, *scores, n = matched(key)
        require(n > 0, "empty P1 cohort")
        cells = [f"{key} ≥{threshold}%", ratio(base, n)]
        for hits in scores:
            shortfall = max(0, threshold - 100 * hits / n)
            outcome = "pass" if threshold * n <= 100 * hits else f"miss by {shortfall:.2f} pp"
            cells.append(f"{ratio(hits, n)} {outcome}")
        goals.append(cells)
    families = ("all", *CUT_FAMILIES)
    sizes = [
        [size, *("/".join(map(str, matched(f"{family}/{size}"))) for family in families)]
        for size in (*BINS, "all")
    ]
    matrices = [network, *(r["confusion"]["specialist"] for r in runs)]
    require(
        all([sum(row) for row in m] == [sum(row) for row in matrices[0]] for m in matrices)
        and sum(map(sum, matrices[0])) == matched("all/all")[-1],
        "inconsistent confusion counts",
    )
    confusion = [
        [label, *(" ".join(map(str, m[i])) for m in matrices)] for i, label in enumerate(labels)
    ]
    outcomes = ", ".join(f"{name} {flag(probe[name]['passed'])}" for name in variants)
    columns = " / ".join(f"{name} correct" for name in variants)
    protocol = (
        " V3 changes the capture protocol by rendering new local rays at one quarter of the pitch."
        if "V3" in probe
        else ""
    )
    return [
        "### B2 · Matched opening classifier",
        "",
        f"Across {probe['attempts']:,} development drafts, P1 scores location-matched operations "
        f"at continuous fitted centres. {outcomes}. Selected {probe['selected']}.{protocol}",
        "",
        *table(["P1 cohort (px)", "Base network", *variants], goals),
        f"Cells give base correct / {columns} / matched, by reference size and family.",
        "",
        *table(["Minor span (px)", *families], sizes),
        "Each confusion vector gives predicted counts in this order — " + ", ".join(labels) + ".",
        "",
        *table(["True kind", "Base network", *variants], confusion),
    ]


def _trials(trials, selected):
    cells = []
    found = False
    for trial in trials:
        t = trial["threshold"]
        cutoff = "on" if t is True else f"{t:g}"
        text = f"{cutoff} {trial['gain']}/{trial['loss']} {trial['p']:.3g}"
        if trial["passed"]:
            text += " ✓"
        if t == selected:
            require(trial["passed"], "selected action failed its gate")
            found = True
            text = f"**{text}**"
        cells.append(text)
    require(found or selected is None, "missing selected gate")
    return " · ".join(cells)


def _actions(gate):
    policy = gate["policy"]
    edits = policy["edits"]
    cells = {}
    for step in gate["edit_gates"]:
        name = step["name"]
        selected = True if name in edits["extra"] else edits.get(name)
        cells[name] = _trials(step["trials"], selected)
    questions = gate["gates"][policy["verifier"]]
    for name, disabled in (("confidence", 0), ("other", 1)):
        selected = policy[name] if policy[name] != disabled else None
        cells[name] = _trials(questions[name], selected)
    return cells


def _counts(histogram):
    return ", ".join(f"{k} {v}" for k, v in sorted(histogram.items())) or "—"


def _verifiers(gates, diagnoses):
    rows = []
    first = []
    for family, gate in gates.items():
        for mode in scan_screen.VERIFIERS:
            r = gate["verifier"][mode]
            a, b = r["legacy"], r["supported"]
            rows.append(
                [
                    family,
                    mode,
                    f"{a['verified_complete']} → {b['verified_complete']} / {r['complete']}",
                    f"{100 * r['complete_gain'] / r['complete']:+.2f}" if r["complete"] else "—",
                    ratio(a["wrong_v3"], a["verified"]),
                    ratio(b["wrong_v3"], b["verified"]),
                    flag(r["enabled"]),
                ]
            )
        mode = gate["policy"]["verifier"]
        r = gate["verifier"][mode]
        histogram = r["diagnosis"]
        first.append(
            [family, mode, ratio(sum(histogram.values()), r["complete"]), _counts(histogram)]
        )
    shifted = [
        [condition.removeprefix("dev_"), *(_counts(hist[condition]) for hist in diagnoses.values())]
        for condition in specialist_panel.DIAGNOSTIC
    ]
    return [
        "### B5 · Dropout and depth support",
        "",
        "Each pair compares the legacy check with the candidate on the same edited drafts. "
        "The gain divides additional verified complete drafts by all complete drafts.",
        "",
        *table(
            [
                "Base",
                "Mode",
                "Verified complete / all complete",
                "Gain (pp)",
                "Legacy wrong v3 / verified",
                "Candidate wrong v3 / verified",
                "Gate",
            ],
            rows,
        ),
        "For the selected mode the legacy check first rejected these complete drafts for an "
        "unexplained opening. The last column traces each refusal through the candidate.",
        "",
        *table(["Base", "Mode", "Opening refusals / complete", "Candidate outcome"], first),
        "The selected verifier's first result on each of 100 development attempts per condition "
        "and seed appears below. These shifts only inform diagnosis.",
        "",
        *table(["Condition", *diagnoses], shifted),
    ]


def _seed_row(label, seed):
    return [
        label,
        seed["failed"],
        seed["continuous"],
        seed["exact"],
        seed["complete"],
        ratio(seed["returned"], seed["n"]),
        ratio(seed["typed"], seed["returned"]),
        ratio(seed["v3"], seed["returned"]),
    ]


def _policy(gates):
    actions = {family: _actions(gate) for family, gate in gates.items()}
    action_rows = [[name, *(a[name] for a in actions.values())] for name in actions["P2"]]
    policy_rows, seed_rows, scope_rows, points = [], [], [], []
    for family, gate in gates.items():
        p, result = gate["policy"], gate["result"]
        thresholds = ", ".join(f"{k} ≤{v:g}" for k, v in p["thresholds"].items())
        verifier = p["verifier"] + (" supported" if p["supported"] else " legacy")
        policy_rows.append(
            [
                family,
                verifier,
                thresholds,
                ", ".join(p["questions"]) or "—",
                f"{p['confidence']:g}/{p['other']:g}",
                result["tier"],
                f"{100 * result['worst']:.2f}%",
            ]
        )
        for label in FAMILIES[family]:
            seed = gate["seeds"][label]
            require(seed["n"] == 1000, "incomplete development seed")
            seed_rows.append(_seed_row(label, seed))
        totals = Counter()
        for seed in gate["seeds"].values():
            totals.update(seed)
        require(
            (totals["n"], totals["returned"], totals["typed"], totals["v3"])
            == (result["attempts"], result["returned"], result["complete"], result["v3"]),
            "policy disagrees with routed seeds",
        )
        if len(FAMILIES[family]) > 1:
            seed_rows.append(_seed_row(family + " pool", totals))
        scope = result["scope"]
        scope_rows.append(
            [
                family,
                *(
                    ratio(scope[k]["wrong"], scope[k]["attempts"])
                    for k in specialist_panel.DEV_SCOPE
                ),
            ]
        )
        pairs = [f"{v['returned']}→{v['complete']}" for v in gate["frontier"]]
        width = max(12, ceil(len(pairs) / 8))
        for i in range(0, len(pairs) or 1, width):
            points.append([f"{family} ({totals['n']})", " · ".join(pairs[i : i + width]) or "—"])
    return [
        "### B1 · Pooled edit and question gates",
        "",
        "At each step on the selected path the entries give cutoff, gains / losses and one-sided p. "
        "A check marks a passing gate. Bold marks the deployed cutoff. The first five gates use "
        "exact-program changes on 3,000 P2 and 1,000 T1 drafts. The last two test withheld errors "
        "against withheld correct answers over 6,384 P2 and 2,128 T1 ordinary and scope attempts. "
        "The step sibling margin must reach 0.4. Count and removal gains must exceed 0.1.",
        "",
        *table(["Action", *actions], action_rows),
        "Policies use the listed checks and optional questions. They ask below the confidence "
        "cutoff or above the other cutoff. A top prediction of other always asks.",
        "",
        *table(
            [
                "Base",
                "Verifier",
                "Checks",
                "Questions",
                "Confidence / other",
                "Tier",
                "Worst scope",
            ],
            policy_rows,
        ),
        "Wrong unconditional returns by v3 use every development scope attempt in the denominator.",
        "",
        *table(["Base", *(p.removeprefix("dev_") for p in specialist_panel.DEV_SCOPE)], scope_rows),
        "Each seed used the same 1,000 ordinary development designs. Exact and complete refer to final drafts.",
        "",
        *table(
            [
                "Base",
                "Failed",
                "Continuous complete",
                "Exact",
                "Complete",
                "Returned / attempts",
                "Typed / returned",
                "v3 / returned",
            ],
            seed_rows,
        ),
        "The full unconstrained frontier gives returns → typed complete among those returns. "
        "Divide the first count by the pool size for coverage and the second by the first for typed precision.",
        "",
        *table(["Base (attempts)", "Nondominated pairs"], points),
    ]


def _diagnoses(rows):
    counts = {name: Counter() for name in specialist_panel.DIAGNOSTIC}
    for row in rows:
        require(row["panel"] in counts, "unexpected diagnostic panel")
        counts[row["panel"]][row["first"]] += 1
    require(all(sum(c.values()) == 100 for c in counts.values()), "incomplete diagnosis")
    return counts


def report(root):
    pools = {f: common.read_unique(root / "numeric" / (f + ".json")) for f in FAMILIES}
    gates = {f: common.read_unique(root / "gates" / (f + ".json")) for f in FAMILIES}
    probe = common.read_unique(root / "specialist/probe.json")
    diagnoses = {}
    for family, labels in FAMILIES.items():
        require(pools[family]["enabled"] == gates[family]["policy"]["numeric"], "numeric drift")
        for label in labels:
            diagnoses[label] = _diagnoses(specialist_study.rows_for(root, label, "diagnosis"))
    lines = [
        "## Development",
        "",
        *_numeric(pools),
        *_probe(probe),
        *_policy(gates),
        *_verifiers(gates, diagnoses),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(report(parser.parse_args().root))
