"""Re-tally locked private results into aggregate Markdown. No inference or geometry calls."""

import argparse
import json

import numpy as np
from collections import Counter
from pathlib import Path

from formacad.data import programs
from formacad.data.private_io import read_unique
from formacad.eval import detail_study as study, readability, scan_frame
from formacad.solvers.type_search import merged_start
from formacad.kernel import program
from formacad.kernel.axial_program import require
from scripts import check_detail, check_readability, check_scan_frame, check_type_search
from scripts import detail_panel as panel

GROUPS = dict(
    held=programs.HOLDOUTS,
    audit=check_readability.AUDIT,
    extra=check_readability.A6,
    novel=panel.NOVEL,
)
STAGES = dict(
    raw="Raw network",
    continuous="Continuous fit",
    final="Type search",
    merged="Merged then searched",
)
SEEDS = tuple(str(seed) for seed in study.SEEDS)


def table(header, rows):
    def line(cells):
        require(len(cells) == len(header), "table column mismatch")
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in rows)])


def frac(row, key, den="n"):
    return f"{row.get(key, 0)}/{row[den]}" if row.get(den, 0) else "—"


def percent(row, key, den):
    if not row[den]:
        return "—"
    lo, hi = readability.wilson(row[key], row[den])
    return f"{100 * row[key] / row[den]:.2f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def cutoff(stats, split):
    return " · ".join(frac(stats[split + "/" + b], "exact") for b in study.BINS)


def gap(stats, split):
    return f"{float(study.gap(stats, split)) * 100:+.2f}"


def oracle(root, run):
    kind = run.split("-")[0]
    folder = root / "oracle" / run
    rows = [read_unique(p) for p in sorted(folder.glob("[0-9]*.json"))]
    indices = [r["index"] for r in rows]
    start = (check_type_search.CONFIRM if run.endswith("-confirm") else check_type_search.START)[
        kind
    ]
    expected = (
        list(range(start, start + len(rows)))
        if kind == "sibling"
        else [i for i, _ in check_type_search.previous.indices(start, 500)]
    )
    require(indices == expected and all(r["kind"] == kind for r in rows), "wrong oracle stream")
    tally = check_type_search.summary(rows)
    require(
        tally == read_unique(folder / "summary.json") and tally["total"]["attempted"] == 500,
        "changed or incomplete oracle",
    )
    if kind != "replay" and "unknown" in tally["by_cuts"]:
        # The source fixes the number of cuts before kernel retries. Keep
        # failed transactions in the corresponding cut bin.
        for row in rows:
            if "cuts" not in row and not row.get("ineligible"):
                row["cuts"] = len(study.cuts(programs.compose(row["index"])))
        tally = check_type_search.summary(rows)
    return tally, rows


def paired_siblings(first, second):
    gained = lost = 0
    for a, b in zip(first, second, strict=True):
        for key in ("index", "ineligible", "truth", "start"):
            require(a.get(key) == b.get(key), "different paired sibling inputs")

        def success(row):
            return bool(row.get("restored")) and "failure" not in row.get("fit", {})

        gained += int(success(b) and not success(a))
        lost += int(success(a) and not success(b))
    return gained, lost


def controls(root):
    scorer = check_detail.gate(root)
    sanity = read_unique(root / "score/sanity/summary.json")
    controls = []
    for i in range(check_scan_frame.START, check_scan_frame.START + 2000):
        row = read_unique(root / "score/sanity" / f"{i}.json")
        if row is not None:
            controls.append(row)
        if len(controls) == 500:
            break
    require(
        dict(check_scan_frame.sanity_summary(controls), scorer=scorer) == sanity,
        "changed sanity counts",
    )
    archive = read_unique(root / "score/replay/summary.json")
    require(archive.pop("scorer") == scorer, "different replay metric")
    require(
        check_scan_frame.replay_summary(
            [read_unique(root / "score/replay" / f"{i}.json") for i in range(2000)]
        )
        == archive,
        "changed replay counts",
    )
    out = [
        "## Score controls and archived predictions",
        "Geometry columns give the number passing the 2×2 rule and the 3×3 sensitivity check. "
        "Each control uses the same 500 designs. The projected label omits residual tilt. "
        f"Its {sanity['projected_failures']} failed rebuilds count as misses.",
        table(
            ["Control", "Pass 2×2", "Pass 3×3"],
            [
                [label, sanity[key + "2"], sanity[key + "3"]]
                for key, label in (
                    ("truth", "Scanned truth"),
                    ("removed", "One cut removed"),
                    ("edited", "One dimension shifted 3 mm"),
                    ("projected", "Scan label rebuilt"),
                )
            ],
        ),
        "Gen-57 uses the original scans and stored drafts. The returned subset uses the historical inspection decision. Complete now uses scan-frame labels.",
        table(
            ["Seed", "Stage", "N", "Exact", "Complete", "2×2", "3×3"],
            [
                [seed, title, r["n"], r["exact"], r["complete"], r["geometry"], r["geometry3"]]
                for seed in check_scan_frame.SEEDS
                for key, title in (
                    ("e", "Raw network"),
                    ("f", "After solver"),
                    ("returned", "Returned after solver"),
                )
                for r in [archive[f"{seed}/{key}/all"]]
            ],
        ),
    ]
    replay, _ = oracle(root, "replay")
    old = replay["total"]
    causes = Counter(replay["causes"])
    require(not old["failures"] and old["before"] == 344, "historical ablation incomplete")
    residual = sum(v for k, v in causes.items() if k.startswith("residual_"))
    tied = causes["tie_mean_ok"] + causes["tie_mean_worse"]
    shoulder = causes["residual_counterbore.shoulder"] + causes["residual_countersink.shoulder"]
    other = 156 - residual - tied - causes["fit_error"]
    out += [
        "## Solver controls with supplied structure",
        f"Of the 156 Gen-57 dimension misses, {tied} tied the better control's worst window, "
        f"{other} failed other residual checks, {causes['fit_error']} had fit errors and "
        f"{residual} changed but missed tolerance. Shoulder depth was the largest error in "
        f"{shoulder} of those {residual}.",
        f"Replaying only the tie decision on the original 500 cases recovered {old['after']}/500 "
        f"versus {old['before']}/500. Across {old['tied']} ties, {old['saturated']} reached the "
        f"saturated window penalty, {old['adopted']} edits were admitted and {old['lost']} old successes were lost. "
        "This diagnostic reuses the data that motivated the change.",
        "For continuous edits, an unchanged worst window can mask improvements elsewhere. "
        "In a tie the worst changed window must improve, with global worst and mean no worse "
        "than both controls. Structural edits still require strict global worst improvement.",
    ]
    first_dim, initial_rows = oracle(root, "dimension")
    mean_rejects = sum(
        not row.get("close")
        and "trial" in info
        and not info["fit_accepted"]
        and info["trial"]["mean"] > min(info[k]["mean"] for k in ("initial", "pose_only"))
        for row in initial_rows
        for info in [row.get("fit", {})]
    )
    first_sibling, first = oracle(root, "sibling")
    paired, second = oracle(root, "sibling-paired")
    gained, lost = paired_siblings(first, second)
    dim, _ = oracle(root, "dimension-confirm")
    sibling, _ = oracle(root, "sibling-confirm")
    d, s = dim["total"], sibling["total"]
    runs = (
        ("Initial dimension", first_dim),
        ("Initial sibling", first_sibling),
        ("Restored sibling, same cases", paired),
        ("Confirmation dimension", dim),
        ("Confirmation sibling", sibling),
    )
    out += [
        f"The first Gen-58 fitter dropped the cut-only proposal. In {mean_rejects} of "
        f"{500 - first_dim['total']['close']} initial dimension misses, a rejected proposal worsened "
        "the mean against at least one control. After seeing these results "
        "we restored the comparison between changing all numbers and retaining the starting stock "
        "and placement while updating cuts. Both use the same estimated tilt. Fitting rays select "
        "the lower mean plus 0.01 times the worst local residual before held checks.",
        f"On the same sibling cases the revision gained {gained} exact restorations and lost {lost}. "
        "Only the fresh dimension and sibling streams starting at 31,400,000 and 31,500,000 "
        "count as confirmation. The original starts were 31,100,000 and 31,000,000 respectively.",
        table(
            [
                "Supplied control",
                "Attempts",
                "Failed cases",
                "Exact",
                "All numbers",
                "Case fit errors",
                "Failed / tried candidates",
            ],
            [
                [
                    name,
                    r["attempted"],
                    r["failures"],
                    r["restored"],
                    r["close"],
                    r["fit_errors"],
                    frac(r, "failed_candidates", "tried"),
                ]
                for name, stats in runs
                for r in [stats["total"]]
            ],
        ),
        f"On fresh one- and two-cut designs the supplied scan label has its cut and repeat "
        f"lengths perturbed independently by up to 3 mm. All numbers were within tolerance "
        f"on {d['before']}/500 starts, {d['strict_close']}/500 under strict continuous acceptance "
        f"and {d['close']}/500 with the tie change. This dimension check excludes STEP. "
        f"There were {d['failures']} failed cases and {d['fit_errors']} fit errors.",
        f"The sibling control screened {s['screened']} designs, skipping {s.get('no_sibling', 0)} without a paired type. "
        "One existing paired operation was swapped uniformly. Each length including placement "
        "was perturbed by up to 1 mm, with angles fixed and up to 128 draws for an executable start. "
        f"Among 500 attempts, {s['invalid_start']} lacked an executable start and {s['failures']} "
        f"failed to produce an evaluated fit. Search restored exact structure on {s['restored']}/500 and all numbers on "
        f"{s['close']}/500. Of {s['tried']} candidate refits, {s['failed_candidates']} failed.",
        table(
            ["Control", "Cuts", "Attempts", "Exact", "Within tolerance"],
            [
                [name, b, r["attempted"], r["restored"], r["close"]]
                for name, stats in runs
                for b in (*study.BINS, "unknown")
                if (r := stats["by_cuts"].get(b))
            ],
        ),
    ]
    return out, sanity["passed"], d["close"]


def verified(root, label, split, selected):
    seal = read_unique(root / (split + ".json"))
    rows = list(check_detail.results(root, label, split))
    require(len(seal) == len(rows), "wrong panel size")
    for row, (p, i) in zip(rows, panel.plan(split), strict=True):
        require(row["sha"] == seal[panel.key(p, i)] == row["draft"]["sha"], "capture mismatch")
    receipt = read_unique(root / "scores" / label / (split + ".receipt"))
    count = int(label.split("-")[1])
    require(
        receipt
        == check_detail.evidence(
            root,
            label,
            split,
            panel.binding(seal),
            check_detail.train_digest(root, count),
            selected,
        ),
        "model receipt mismatch",
    )
    return rows


def stage_stats(rows, merged):
    stages = ["raw", "continuous", "final"] + (["merged"] if merged else [])
    stats = {stage: study.summarize(rows, stage) for stage in stages}
    for row in rows:
        key = row["panel"]
        totals = stats["final"][key]
        for metric in ("exact", "complete", "geometry"):
            delta = row["final"].get(metric, 0) - row["continuous"].get(metric, 0)
            for sign, suffix in ((1, "gained"), (-1, "lost")):
                k = metric + "_" + suffix
                totals[k] = totals.get(k, 0) + int(delta == sign)
        for k, value in dict(
            changed=row["fit"].get("changed_type", False),
            failed="failure" in row["fit"] or row["draft"]["code"] is None,
            fit_errors=row["fit"].get("fit_error", False),
            tried=row["fit"].get("tried", 0),
            invalid=row["fit"].get("failed_candidates", 0),
        ).items():
            totals[k] = totals.get(k, 0) + int(value)
    return stats


def collect(root):
    winner = read_unique(root / "winner.json")
    locked = read_unique(root / "selection.json")
    require(locked["winner"] == check_readability.digest(root / "winner.json"), "winner changed")
    choice = study.select(winner["short"], locked["long"], winner["arm"])
    require(choice == locked["choice"], "selection changed")
    dev = {}
    for arm, n in [*((a, 600000) for a in study.ARMS), (choice["arm"], 2400000)]:
        label = check_detail.name(arm, 96000, n, 5800)
        rows = verified(root, label, "dev", None)
        stats = study.summarize(rows)
        expected = locked["long"] if n == 2400000 else winner["short"][arm]
        # Extended scoring fills geometry and STEP fields after selection.
        for group, r in expected.items():
            for k, v in r.items():
                if k not in ("geometry", "geometry3", "complete"):
                    require(stats[group][k] == v, "development ranking changed")
        dev[f"{arm} {n // 1000}k"] = stats
        if arm == choice["arm"] and n == choice["presentations"]:
            fitted = stage_stats([r for r in rows if r["panel"] == "dev"], choice["merged"])
    optional = check_detail.name("B", 96000, 600000, 5800)
    if (root / "scores" / optional).exists():
        dev["B matched (outside selection)"] = study.summarize(
            verified(root, optional, "dev", None)
        )
    final = {}
    selection = check_readability.digest(root / "selection.json")
    for seed in SEEDS:
        label = check_detail.name(choice["arm"], choice["count"], choice["presentations"], seed)
        train = verified(root, label, "dev", selection)
        rows = verified(root, label, "test", selection)
        stages = stage_stats(rows, choice["merged"])
        stages["raw"].update(study.summarize(train))
        for group, classes in GROUPS.items():
            for name in classes:
                require(
                    stages["raw"][group + "/" + name]["n"] == (64 if group == "held" else 24),
                    "incomplete challenge class",
                )
        final[seed] = stages
    return choice, dev, fitted, final


def gate_table(final, sanity, dimensions):
    decisions = {s: study.gates(v["raw"], v["final"], sanity, dimensions) for s, v in final.items()}

    def cell(value):
        if isinstance(value, list):
            return " · ".join(map(cell, value))
        return "pass" if value else "miss"

    labels = [
        "G1 shared controls",
        "G2 raw exact, ≥90/70/45/25% by cuts",
        "G3 raw type ≥90%, small ≥80%, rims ≥95%",
        "G4 searched complete ≥40%, shared dimensions ≥80%",
        "G5 returned 2×2 ≥90%, complete ≥75%, coverage ≥30%, wrong ≤2% each on extra and novel",
        "G6 absolute raw gap ≤5 points",
    ]
    return table(
        ["Target", *SEEDS],
        [
            [label, *(cell(decisions[s][f"G{i}"]) for s in SEEDS)]
            for i, label in enumerate(labels, 1)
        ],
    )


def stage_row(label, key, r):
    returned = key != "raw"
    return [
        label,
        STAGES[key],
        r["n"],
        r["executable"],
        r["exact"],
        r["complete"],
        f"{r['geometry']} / {r['geometry3']}",
        frac(r, "type", "type_n"),
        r["returned"] if returned else "—",
        f"{r['returned_geometry']} / {r['returned_geometry3']} / {r['returned_complete']}"
        if returned
        else "—",
    ]


def baseline_table(root, final):
    seal = read_unique(root / "test.json")
    rows = []
    for i in range(panel.SIZE["test"]):
        key = panel.key("test", i)
        row = read_unique(root / "controls" / (key + ".json"))
        require(row["panel"] == "test" and row["sha"] == seal[key], "control mismatch")
        rows.append(row)
    variants = [
        (label, study.summarize(rows, key)["test"])
        for key, label in (
            ("fixed", "Constant"),
            ("box", "Bounding box"),
            ("nearest", "Retrieval"),
            ("rule", "Numerical rule"),
        )
    ]

    def cells(r, inspected):
        counts = " / ".join(
            str(r[k]) for k in ("executable", "exact", "complete", "geometry", "geometry3")
        )
        returns = (
            [
                percent(r, k, d)
                for k, d in (
                    ("returned", "n"),
                    ("returned_geometry", "returned"),
                    ("returned_complete", "returned"),
                )
            ]
            if inspected
            else ["—"] * 3
        )
        return [counts, percent(r, "complete", "n"), *returns]

    ladder = [[label, *cells(r, False)] for label, r in variants]
    for stage in ("raw", "final"):
        columns = [cells(final[seed][stage]["test"], stage == "final") for seed in SEEDS]
        ladder.append([STAGES[stage], *("<br>".join(col) for col in zip(*columns, strict=True))])
    return (
        "## Controls on the same 2,000 confirmation cases\n\n"
        "Read stacked entries in seed order 5801, 5802, 5803. Only the searched arm has the primary "
        "inspection policy. Dashes mean inapplicable. Brackets give 95% Wilson intervals over "
        "synthetic cases within each seed. Seeds share cases. These intervals do not measure transfer "
        "to other generators.\n\n"
        + table(
            [
                "Rung",
                "Build / exact / complete / 2×2 / 3×3",
                "All complete",
                "Coverage",
                "Returned 2×2",
                "Returned complete",
            ],
            [
                [letter + " · " + label, *values]
                for letter, (label, *values) in zip("abcdef", ladder, strict=True)
            ],
        )
    )


def report(choice, dev, fitted, final, sanity, dimensions):
    stats = [(name, s, "dev") for name, s in dev.items()] + [
        (seed, final[seed]["raw"], "test") for seed in SEEDS
    ]
    head = [
        "Run",
        "Stage",
        "N",
        "Build",
        "Exact",
        "Complete",
        "2×2 / 3×3",
        "Type",
        "Returned",
        "Returned 2×2 / 3×3 / complete",
    ]
    out = [
        "## Raw network comparisons",
        "Development uses seed 5800. Confirmation uses three fresh seeds on the same panel. "
        "Cut bins are 0, 1, 2 and 3–4 source cuts. The signed gap in percentage points subtracts "
        "fresh exact from re-scanned training exact. Unbuildable predictions count as misses.",
        table(
            [
                "Run",
                "Build",
                "Cut count",
                "Both rims",
                "One-cut type",
                "Exact by cuts",
                "Fresh exact",
                "Re-scan exact",
                "Gap",
            ],
            [
                [
                    name,
                    r["executable"],
                    frac(r, "count"),
                    frac(r, "rim"),
                    frac(r, "type", "type_n"),
                    cutoff(s, p),
                    frac(r, "exact"),
                    frac(s["train"], "exact"),
                    gap(s, p),
                ]
                for name, s, p in stats
                for r in [s[p]]
            ],
        ),
        f"Rules 1–3 selected {choice['arm']} with {choice['presentations']:,} presentations "
        f"on {choice['count']:,} designs. "
        + (
            "Rule 4 triggered. The merged comparison starts each pair as blind or counterbore and lets search separate them."
            if choice["merged"]
            else "Rule 4 did not trigger."
        ),
        "## Paired development and confirmation",
        "All stages use the same attempts within a run. Complete includes STEP reopen. "
        "Returned means inspection only. The final gate uses type search with the original grammar.",
        table(
            head,
            [stage_row("Dev", k, s["dev"]) for k, s in fitted.items()]
            + [stage_row(seed, k, s["test"]) for seed in SEEDS for k, s in final[seed].items()],
        ),
        table(
            ["Run", "Stage", "Exact by cuts", "Complete by cuts", "2×2 by cuts", "3×3 by cuts"],
            [
                [
                    name,
                    STAGES[k],
                    cutoff(s, p),
                    *[
                        " · ".join(str(s[p + "/" + b][m]) for b in study.BINS)
                        for m in ("complete", "geometry", "geometry3")
                    ],
                ]
                for name, stages, p in [
                    ("Dev", fitted, "dev"),
                    *((seed, final[seed], "test") for seed in SEEDS),
                ]
                for k, s in stages.items()
            ],
        ),
        "Each gain or loss below compares type search with continuous fitting on the same draft. "
        "Failed transactions include missing drafts. Candidate failures count individual refits.",
        table(
            [
                "Run",
                "Structural edits",
                "Exact +/−",
                "Complete +/−",
                "2×2 +/−",
                "Failed transactions",
                "Failed candidates",
            ],
            [
                [
                    name,
                    r["changed"],
                    *(
                        f"{r[k + '_gained']} / {r[k + '_lost']}"
                        for k in ("exact", "complete", "geometry")
                    ),
                    r["failed"],
                    frac(r, "invalid", "tried"),
                ]
                for name, r in [
                    ("Dev", fitted["final"]["dev"]),
                    *((seed, final[seed]["final"]["test"]) for seed in SEEDS),
                ]
            ],
        ),
        "## Confirmation targets",
        gate_table(final, sanity, dimensions),
        "Scope checks count visibly wrong returns against all attempts. A wrong return fails the 2×2 test. "
        "The extra and novel panels have no typed reference.",
        table(
            ["Seed", "Panel", "Attempts", "Returned", "Returned 2×2 / 3×3", "Wrong / attempts"],
            [
                [
                    seed,
                    p,
                    r["n"],
                    r["returned"],
                    f"{r['returned_geometry']} / {r['returned_geometry3']}",
                    frac(r, "wrong"),
                ]
                for seed in SEEDS
                for p in ("extra", "novel")
                for r in [final[seed]["final"][p]]
            ],
        ),
        "<details>\n<summary>Feature sizes, cut types, held groups and auditor classes</summary>",
        "One-cut type requires exactly one predicted cut of the right kind. Size uses the largest "
        "entry span divided by capture pitch. Bins are left-inclusive.",
        table(
            ["Raw network", "Under 8 px", "8–16 px", "16–32 px", "32+ px", *program.CUTS],
            [
                [name, *(frac(s[p], k, k + "_n") for k in (*study.SIZES, *program.CUTS))]
                for name, s, p in stats
            ],
        ),
        "The next table gives raw exact, searched exact, searched complete and searched 2×2 / 3×3 passes. "
        "Each held group has 64 attempts. Each audit class has 24.",
        table(
            ["Panel", "Class", *SEEDS],
            [
                [
                    p,
                    name,
                    *[
                        f"{a['exact']} · {b['exact']} · {b['complete']} · {b['geometry']} / {b['geometry3']}"
                        for seed in SEEDS
                        for a, b in [
                            (
                                final[seed]["raw"][p + "/" + name],
                                final[seed]["final"][p + "/" + name],
                            )
                        ]
                    ],
                ]
                for p in ("held", "audit")
                for name in GROUPS[p]
            ],
        ),
        "Out-of-scope cells give returns, wrong returns and 3×3 passes among returns after search. "
        "Each class has 24 attempts.",
        table(
            ["Panel", "Class", *SEEDS],
            [
                [
                    p,
                    name,
                    *[
                        f"{r['returned']} · {r['wrong']} · {r['returned_geometry3']}"
                        for seed in SEEDS
                        for r in [final[seed]["final"][p + "/" + name]]
                    ],
                ]
                for p in ("extra", "novel")
                for name in GROUPS[p]
            ],
        ),
        "</details>",
    ]
    return out


def diagnostics(root, choice):
    """Post-selection audit only. Never feed projected truth into fitting."""
    rows = []
    for seed in (5800, *study.SEEDS):
        split = "dev" if seed == 5800 else "test"
        count = 96000 if seed == 5800 else choice["count"]
        label = check_detail.name(choice["arm"], count, choice["presentations"], seed)
        folder = root / "scores" / label
        totals = Counter()
        for i in range(panel.SIZE[split]):
            key = panel.key(split, i)
            row = read_unique(folder / (key + ".json"))
            info = row["fit"]
            if info.get("changed_type") and info.get("proposed_action") == "rim":
                totals["rim"] += 1
                delta = row["final"].get("exact", 0) - row["continuous"].get("exact", 0)
                totals["gain"] += int(delta > 0)
                totals["loss"] += int(delta < 0)
            if choice["merged"] and row["raw"].get("executable"):
                with np.load(root / "panel" / (key + ".npz"), allow_pickle=False) as data:
                    truth = json.loads(str(data["metadata"]))["truth"]
                totals["coarse"] += int(
                    scan_frame.errors(merged_start(truth), merged_start(row["draft"]["code"]))
                    is not None
                )
        rows.append(
            [
                seed,
                panel.SIZE[split],
                totals["rim"],
                totals["gain"],
                totals["loss"],
                totals["coarse"] if choice["merged"] else "—",
            ]
        )
    return (
        "### What changed during search\n\n"
        "This post-selection check counts rim edits that passed the held-ray rule. Gains and losses compare exact structure with the continuous draft. "
        "Coarse exact compares the original executable draft and reference after collapsing both sibling pairs in the labels only. "
        "It gives no credit for invalid drafts and does not test the rebuilt representative. Seed 5800 uses development.\n\n"
        + table(
            [
                "Seed",
                "Attempts",
                "Rim edits",
                "Exact gained",
                "Exact lost",
                "Coarse exact before fit",
            ],
            rows,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    out, sanity, dimensions = controls(root)
    study_results = collect(root)
    out.extend(report(*study_results, sanity, dimensions))
    out.insert(out.index("## Confirmation targets"), diagnostics(root, study_results[0]))
    out.insert(out.index("## Confirmation targets"), baseline_table(root, study_results[-1]))
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
