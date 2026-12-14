"""Recount the original four checkpoints separately from independent T1 replication.

The historical comparison has just one T1 checkpoint. Never substitute these
numbers for the six-checkpoint report or pad the two untrained seeds.
"""

import argparse
from collections import Counter
from pathlib import Path

from formacad.kernel.axial_program import require
from scripts import (
    replication_openings,
    replication_panel,
    replication_study as study,
    report_replication as report,
)
from scripts.report_aperture import ratio, table


def recount(row):
    """Check stored decisions before tallying attempts. Do not rerun inference or fitting."""
    if "signals" in row:
        verify, returned = study.decisions(row["signals"], row["guard"] != "pass")
        require(verify == row["verified"] and returned == row["returned"], "decision mismatch")
    else:
        require(row["failure"] and not any(row["verified"].values()), "missing signals")
    return report._count(row)


def original_rows(root):
    for label in study.LABELS[:4]:
        run = study.bind(root, label)
        for split in replication_panel.GROUPS:
            yield from study.checked(run, label, split)


def summarize(rows, sizes):
    labels = [int(s[-4:]) for s in study.LABELS[:4]]
    cases = {k: {} for k in sizes}
    for row in rows:
        name, i, seed = row["panel"], row["index"], row["seed"]
        require(
            name in cases
            and seed in labels
            and 0 <= i < sizes[name]
            and (i, seed) not in cases[name],
            "duplicate or unexpected control",
        )
        cases[name][i, seed] = recount(row)
    result = {}
    for name, grid in cases.items():
        require(len(grid) == sizes[name] * len(labels), "incomplete original controls")
        seeds = {s: Counter() for s in labels}
        groups = {"P2": Counter(), "T1": Counter()}
        pairs = []
        for i in range(sizes[name]):
            require(len({grid[i, s][1] for s in labels}) == 1, "misaligned cases")
            pair = [Counter(), Counter()]
            for s in labels:
                c = grid[i, s][0]
                seeds[s].update(c)
                pair[int(s == 6100)].update(c)
            groups["P2"].update(pair[0])
            groups["T1"].update(pair[1])
            pairs.append(pair)
        diff, _ = report._paired(pairs, 5000, name in report.SCOPE)
        result[name] = dict(seeds=seeds, groups=groups, delta=diff)
    return result


def render(root):
    panels = summarize(original_rows(root), replication_panel.SIZE)
    test = panels["test"]
    base, decisions, shifts = [], [], []
    for label, c in [*test["seeds"].items(), *test["groups"].items()]:
        base.append([label, *(ratio(c[k], c[d]) for k, d in report.BASE.items())])
    base.append(["6100 − P2", *(report._delta(test["delta"][k]) for k in report.BASE)])
    for name, panel in panels.items():
        for label, c in panel["groups"].items():
            if name in report.MAIN:
                for mode in report.MODES:
                    decisions.append(
                        [name, label, mode, *report._rates(c, mode, name in report.SCOPE)]
                    )
            else:
                shifts.append(
                    [
                        name,
                        label,
                        ratio(c["continuous"], c["n"]),
                        ratio(c["complete"], c["n"]),
                        *report._rates(c, "guard", False),
                    ]
                )
    scope = []
    for seed, c in test["seeds"].items():

        def triple(name):
            g = panels[name]["seeds"][seed]
            return f"{g['guard_wrong']}/{g['guard_returned']}/{g['n']}"

        scope.append([seed, *report._rates(c, "guard", False), *(triple(n) for n in report.SCOPE)])
    failures = []
    for name, data in panels.items():
        failures.append(
            [
                name,
                *(
                    f"{c['raw_failed']}/{c['failed']}/{c['interrupted']}/{c['n']}"
                    for c in data["seeds"].values()
                ),
            ]
        )
    return "\n".join(
        [
            "### Original checkpoint controls",
            "",
            "P2 pools seeds 6001–6003. T1 uses 6100 alone. These rows cannot establish seed replication. "
            "Differences in percentage points use 5,000 paired design bootstrap draws with fixed weights. "
            "The 95% percentile intervals are pointwise.",
            "",
            *table(
                [
                    "Test",
                    "Raw executable",
                    "Raw exact",
                    "Continuous complete",
                    "Final exact",
                    "Final complete",
                    "Exact <8 px",
                    "Type 4–8 px",
                ],
                base,
            ),
            *table(["Panel", "Group", "Rule", *report.HEADERS], decisions),
            "Guarded returns by seed. Scope cells give wrong / returned / attempted.",
            "",
            *table(["Seed", *report.HEADERS, *report.SCOPE], scope),
            "Paired shifts under the guard.",
            "",
            *table(
                ["Panel", "Group", "Continuous complete", "Final complete", *report.HEADERS], shifts
            ),
            "Raw grading failures / failed inference or fit / interrupted subset / attempted. "
            "The first two categories can overlap.",
            "",
            *table(["Panel", *test["seeds"]], failures),
            replication_openings.render(root, "V3", study.LABELS[:4]),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(render(parser.parse_args().root))
