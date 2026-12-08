"""Aggregate-only Markdown fragments from re-tallied sealed evaluation rows."""

from formacad.data import programs
from formacad.eval import readability as metrics
from scripts import check_readability as check


def markdown(headers, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)]) + "\n"


def pair(row, arm):
    if row is None or arm + "_exact" not in row:
        return "—"
    exact = row[arm + "_exact"] if row["typed"] else "n/a"
    complete = row[arm + "_complete"] if row["typed"] else "n/a"
    return f"{exact} / {row[arm + '_geometry']} / {complete}"


def groups(stats, key):
    return [key, *[key + "/" + k for k in metrics.BINS if key + "/" + k in stats]]


def ladder(base, models, key, labels):
    sections = groups(base, key)
    headers = [
        "Rung",
        *[f"{s.split('/')[-1] if s != key else 'All'} ({base[s]['n']})" for s in sections],
    ]
    rows = []
    for arm, title in zip(
        "abcdef", ("fixed", "box", "retrieval", "rules", "raw network", "after solver"), strict=True
    ):
        cells = []
        for s in sections:
            if arm in "abcd":
                cells.append(pair(base[s], arm))
            else:
                cells.append(
                    "<br>".join(
                        f"{label} {pair(m[s], arm)}"
                        for label, m in zip(labels, models, strict=True)
                        if arm + "_exact" in m[s]
                    )
                    or "—"
                )
        rows.append([arm + " · " + title, *cells])
    return markdown(headers, rows)


def interval(k, n):
    ci = metrics.wilson(k, n)
    if ci is None:
        return "0/0 (undefined)"
    return f"{k}/{n} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def result(value):
    return "pass" if value else "miss"


def summary_table(final):
    rows = []
    for seed, stats in zip(metrics.SEEDS, final, strict=True):
        tests = metrics.gates(stats, programs.HOLDOUTS, check.AUDIT)
        test = stats["test"]
        dx = metrics.rate(stats, "train") - metrics.rate(stats, "test")
        rows.append(
            [
                seed,
                pair(test, "e"),
                pair(test, "f"),
                " / ".join(map(result, tests["T1"])),
                result(tests["T2"]),
                f"{100 * dx:+.2f} pp {result(tests['T3'])}",
                f"{test['recovered']}/{test['e_cuts_exact']} {result(tests['T4_complete'])}",
                " / ".join(map(result, tests["T5"])),
                f"{test['right']}/{test['returned']} {result(tests['T6'])}",
                f"{sum(stats['audit10/' + g]['e_exact'] >= 12 for g in check.AUDIT)}/11 {result(tests['T7'])}",
            ]
        )
    return markdown(
        [
            "Seed",
            "Raw E/G/C of 2,000",
            "Fitted E/G/C of 2,000",
            "T1 by cuts",
            "T2",
            "T3 gap",
            "T4 conditional",
            "T5 by group",
            "T6 right among returned",
            "T7 classes",
        ],
        rows,
    )


def decisions(choices, selection):
    rows = []
    for label, stats in choices:
        n = sum(stats["dev/" + b]["n"] for b in metrics.BINS[2:])
        multi = sum(stats["dev/" + b]["e_exact"] for b in metrics.BINS[2:])
        geom = sum(stats["dev/" + b]["e_geometry"] for b in metrics.BINS[2:])
        gap = metrics.rate(stats, "train") - metrics.rate(stats, "dev")
        rows.append(
            [
                label,
                pair(stats["train"], "e"),
                pair(stats["dev"], "e"),
                f"{100 * gap:+.2f}",
                f"{pair(stats['dev/1'], 'e')} of {stats['dev/1']['n']}",
                f"{multi} / {geom} of {n} ({100 * multi / n:.2f}% exact)",
            ]
        )
    text = [
        markdown(
            [
                "Arm",
                "Re-scan E/G/C of 1,000",
                "Development E/G/C of 1,000",
                "Exact gap (pp)",
                "One cut E/G/C",
                "Two or more E/G",
            ],
            rows,
        ),
        f"The rules select **{selection['winner']} on {selection['count']:,} designs**. Only the 96k comparisons enter the choice. The data size doubles for an A re-scan lead strictly above 15 points. Among arms within three points of the best pooled multi-cut exact rate, the highest one-cut rate wins. An exact tie favors A, then B, C6 and C12 in that order.",
    ]
    if selection["probe"]:
        proposal = selection["proposed"]
        text.append(
            "The one-cut rate is below 50%. The scope probe ranks subsets reaching 70% on one-cut development cases by their number of such cases. Axial permits top or bottom. Round excludes slots and rectangular pockets. Single excludes patterns. Intersections are shown as well. These are exploratory filters on the same development rows."
        )
        text.append(
            "The largest qualifying restriction is **" + proposal + "**."
            if proposal
            else "**No tested restriction qualifies.**"
        )
        stats = dict(choices)[selection["winner"] + " 96k"]
        rows = []
        for s in metrics.SCOPES:
            for k in groups(stats, "scope/" + s):
                if k in stats:
                    r = stats[k]
                    rows.append(
                        [
                            k,
                            r["n"],
                            pair(r, "e"),
                            f"{100 * r['e_exact'] / r['n']:.1f}",
                            f"{100 * r['e_geometry'] / r['n']:.1f}",
                        ]
                    )
        text.append(markdown(["Filter / cuts", "N", "Raw E/G/C", "Exact %", "Geometry %"], rows))
    else:
        text.append("The one-cut rate did not trigger the scope probe.")
    return "\n\n".join(text)


def verifier(stats, key):
    r = stats[key]
    return [
        r["n"],
        pair(r, "e"),
        pair(r, "f"),
        f"{r['returned']}/{r['n']} ({100 * r['returned'] / r['n']:.1f}%)",
        r["returned_exact"] if r["typed"] else "n/a",
        r["right"],
        interval(r["wrong"], r["n"]),
        interval(r["wrong"], r["returned"]),
    ]


def report(root):
    selected = check.locked(root)
    choices = [
        (f"{arm} {count // 1000}k", check.verified(root, check.label(arm, count, 5700), "dev"))
        for arm, count in check.comparisons(selected["with_c"])
    ]
    base = {
        k: v for split in ("dev", "test") for k, v in check.verified(root, "base", split).items()
    }
    final = []
    for seed in metrics.SEEDS:
        name = check.label(selected["winner"], selected["count"], seed)
        final.append(
            {
                k: v
                for split in ("dev", "test")
                for k, v in check.verified(root, name, split).items()
            }
        )
    labels = [label for label, _ in choices] + list(map(str, metrics.SEEDS))
    models = [m for _, m in choices] + final
    lines = [
        "## Reading the results",
        "E/G/C gives counts of exact features, geometry right and complete, in that order. Every count uses the full displayed denominator unless explicitly conditional. A failed build, timeout or missing draft earns zero. Raw network and after-solver drafts are diagnostics before refusal. Returned results additionally require the verifier. A dash means no run. The extra audit controls have geometry targets only, so their typed scores are n/a.",
        "Exact requires a valid solid and a canonical typed multiset, including feature associations and repeat counts. Complete also requires every matched continuous field within 1 mm or degree and STEP reopen. The STEP check measures kernel consistency. Geometry compares six clean 128² renders without alignment. The cube uses the truth midpoint and largest span plus 8 mm across 126 pitches. A draft outside the frame fails. Every sliding 3×3 window must agree on every support pixel and have mean absolute depth error at most 1 mm over hits. One differing silhouette pixel can therefore fail an otherwise close draft.",
        "Counts refer to source cut operations before repeat expansion. Empty cut bins are omitted. Rows share designs across methods, noise levels and seeds. They are never pooled as independent evidence.",
        "## Development and selection",
        decisions(choices, selected),
        "The first 1,000 training programs were scanned again with independent pose, dropout and noise. Development uses 1,000 new designs starting at index 5,000,000. The comparisons use seed 5700. C6 and C12, when present, share weights. Final seeds repeat both diagnostics. Development uses only raw predictions.",
        "The controls are a fixed program, a measured bounding box with a proportional bore, nearest retrieval and the historical rule route. Retrieval searches both clean poses of the **same 96,000-design bank** for all comparisons, including smaller training runs. It can retrieve the identical program on re-scans. The rules receive the same capture reduced to 64² by 2×2 averaging of hits, requiring at least two hits. These controls do not enter selection.",
        "### Re-scanned training",
        ladder(base, models, "train", labels),
        "### Development",
        ladder(base, models, "dev", labels),
        "## Final tests",
        "Test uses 2,000 new designs starting at index 6,000,000. Five held groups have 64 designs each. Audit labels follow the eleven Gen-55 descriptions. Extra labels independently implement the eleven A6 descriptions. Each audit class has 24 designs scanned at both 0.10 and 0.30 mm with paired pose and dropout. The 0.10 mm result is primary for T7. Ordinary panels use the full random noise range.",
        "T1 requires 90%, 70%, 45% and 20% exact in cut bins 0, 1, 2 and 3–4. T2 checks paired reporting. T3 requires an absolute re-scan versus test gap of at most 15 points. T4 conditional requires fitted completeness on at least 60% of raw exact test designs with cuts. The separate oracle threshold is 80%. T5 requires 40% exact in each held group, ordered "
        + ", ".join(programs.HOLDOUTS)
        + ". T6 requires geometry right on at least 90% of returned test drafts. T7 requires at least 12 exact per class in six classes.",
        summary_table(final),
    ]
    primary = ("test", "held", "audit10", "audit30", "extra10", "extra30")
    detailed = ["held/" + g for g in programs.HOLDOUTS] + [
        p + str(level) + "/" + g
        for p, classes in (("audit", check.AUDIT), ("extra", check.A6))
        for g in classes
        for level in check.LEVELS
    ]
    for k in primary:
        lines.extend(["### " + k, ladder(base, final, k, list(map(str, metrics.SEEDS)))])
    rows = []
    for seed, stats in zip(metrics.SEEDS, final, strict=True):
        for k in groups(stats, "test"):
            r = stats[k]
            gap = metrics.rate(stats, k.replace("test", "train")) - metrics.rate(
                stats, k.replace("test", "dev")
            )
            rows.append(
                [
                    seed,
                    k,
                    r["n"],
                    pair(r, "e"),
                    pair(r, "f"),
                    f"{100 * gap:+.2f}",
                    f"{r['recovered']}/{r['e_cuts_exact']}" if r["e_cuts_exact"] else "undefined",
                    r["gained"],
                    r["lost"],
                    r["failures"],
                    r["fit_failures"],
                ]
            )
    lines.extend(
        [
            "### Fit and re-scan diagnostics",
            "Gains and losses compare complete status per design. Recovery uses only raw exact designs with cuts. The gap compares raw re-scans to development in the same cut bin. Decode and fit failures count raised prediction errors and failed fit transactions. Other invalid or refused drafts remain in the denominators.",
            markdown(
                [
                    "Seed",
                    "Cuts",
                    "N",
                    "Raw E/G/C",
                    "Fitted E/G/C",
                    "Gap (pp)",
                    "Recovery",
                    "Gains",
                    "Losses",
                    "Decode failures",
                    "Fit failures",
                ],
                rows,
            ),
            "### Returned drafts",
            "Wrong means a returned draft failed geometry. Brackets give pointwise 95% Wilson intervals in percent, first per attempt and then conditional on return. Zero returns leave conditional error undefined. A6 cut bins count the bracket relief as one subtraction, the thin plate as four holes and the grid as two linear patterns.",
        ]
    )
    header = [
        "Panel / cuts",
        "Seed",
        "N",
        "Raw E/G/C",
        "Fitted E/G/C",
        "Returned",
        "Returned exact",
        "Returned right",
        "Wrong per attempt",
        "Wrong per return",
    ]
    for title, keys in (("All panels", primary), ("Per class", detailed)):
        rows = []
        for k in keys:
            sections = groups(final[0], k)
            if len(sections) == 2:
                sections = sections[1:]
            for section in sections:
                for seed, stats in zip(metrics.SEEDS, final, strict=True):
                    rows.append([section, seed, *verifier(stats, section)])
        lines.extend(
            ["<details><summary>" + title + "</summary>", markdown(header, rows), "</details>"]
        )
    lines.append("<details><summary>All six methods by class and cut count</summary>")
    for k in detailed:
        lines.extend(["#### " + k, ladder(base, final, k, list(map(str, metrics.SEEDS)))])
    lines.append("</details>")
    return "\n\n".join(lines)
