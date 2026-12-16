"""Render aggregate reference-study tables from a verified local recount."""

import argparse
from pathlib import Path

from formacad.data import private_io
from scripts import check_dialogue, check_familiar


def _labels(old, new, *, substitutions):
    return {
        "constant": "Fixed graph",
        "nearest": "Nearest graph",
        "transfer": "Aligned",
        "directed": "Aligned + direction",
        "converted": "Aligned + direction + fit",
        "parser": "Label parser",
        "previous": old + " raw",
        "previous_review": old + " review",
        "previous_consensus": old + " vote",
        **({"updated_guard": old + " with new reviewer"} if substitutions else {}),
        "no_owner": new + " without owner",
        "no_issue": new + " without issue",
        "network": new + " raw",
        "review": new + " review",
        **({"legacy_guard": new + " with old reviewer"} if substitutions else {}),
        "consensus": new + " vote",
    }


LABELS = _labels("Gen-69", "Gen-70", substitutions=True)
GROUNDING_LABELS = _labels("Gen-70", "Gen-71", substitutions=False)


def table(header, rows):
    def row(values):
        if len(values) != len(header):
            raise ValueError("incomplete report row")
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([row(header), row(["---"] + ["---:"] * (len(header) - 1)), *map(row, rows)])


def count(item):
    return f"{item['exact']}/{item['n']} ({item['wrong']})"


def interval(item):
    low, high = item["ci"]
    return f"{100 * item['delta']:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"


def render(
    stats,
    summary,
    supplemental=None,
    *,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    old, new = ("Gen-70", "Gen-71") if grounding else ("Gen-69", "Gen-70")
    labels = GROUNDING_LABELS if grounding else LABELS
    if amendments or retention or subwords:
        old, new = (
            ("Gen-73", "Gen-74")
            if subwords
            else ("Gen-72", "Gen-73")
            if retention
            else ("Gen-71", "Gen-72")
        )
        amendments = True
        labels = _labels(old, new, substitutions=False)
        grounding = True
    older, newer = stats["vocab"]
    if set(stats["complete"]["arms"]) != set(labels):
        raise ValueError("inconsistent comparison")
    if grounding:
        if supplemental is not None:
            raise ValueError("unexpected supplemental evidence")
    elif not supplemental or supplemental["vocab"] != [older, newer]:
        raise ValueError("inconsistent comparison")
    unknown = f"Unknown {older} / {newer}"

    def rate(k):
        s = summary[k]
        return f"{s['prior_unknown'] / s['prior_tokens']:.2%} / {s['unknown'] / s['tokens']:.2%}"

    if grounding:
        reviewer_note = (
            "Both votes use the same measurement reviewer. Gen-74 composes subwords inside "
            "each token. Unknown counts refer to the unchanged whole-word vocabulary. "
            if subwords
            else "Gen-73 adds occurrence review. "
            if retention
            else "Both votes use the same rule reviewer. "
        )
        matched = dict(
            before_omission="Before omission" if amendments else "Before withdrawal",
            ask_omission="Withdrawn or unclear" if amendments else "Withdrawn",
            before_conflict="Before conflict",
            ask_conflict="Conflict",
            before_unsupported="Before change",
            ask_unsupported="Unsupported",
        )
    else:
        reviewer_note = (
            "Reviewer substitutions keep the weights, vocabulary and confidence threshold fixed. "
        )
        matched = dict(
            ask_omission="Omission",
            ask_conflict="Conflict",
            ask_unsupported="Unsupported",
            omitted_quantity="Quantity removed",
            explicit_length="Explicit insertion",
            ambiguous_length="Unclear length",
        )
    yield "## Results by method"
    yield (
        "Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs "
        "the exact graph. Withholding is correct on a negative. Raw and individual review "
        "pool three seeds, while each vote returns one decision. "
        f"{reviewer_note}Unknown-token rates use {older} entries for {old} and {newer} for {new}. "
        f"The six deterministic controls use the {new} input stream without learning a vocabulary."
    )
    for title, groups in [
        (
            "New requests",
            dict(
                plate="Plate",
                ring="Ring",
                planter="Planter",
                shaft="Shaft",
                complete="Complete",
                negative="Negative",
            ),
        ),
        ("Matched changes", matched),
        (
            "Exposed development requests",
            dict(
                shaft_dialogue="Shafts 67",
                shaft_components="Shafts 68",
                shaft_pairs="Shafts 69",
                **({"shaft_references": "Shafts 70"} if grounding else {}),
                **({"shaft_attribution": "Shafts 71"} if amendments else {}),
                **({"shaft_revisions": "Shafts 72"} if retention or subwords else {}),
                **({"shaft_retention": "Shafts 73"} if subwords else {}),
                dev_complete="All complete",
                dev_negative="All negatives",
            ),
        ),
    ]:
        yield "### " + title
        rows = [[unknown, *map(rate, groups)]]
        for arm, label in labels.items():
            rows.append([label, *[count(summary[k]["arms"][arm]) for k in groups]])
        yield table(["Method", *groups.values()], rows)
    yield "### Replication and paired changes"
    comparisons = {
        "network-previous": "Raw change",
        "consensus-previous_consensus": "Voted change",
    }
    note = (
        "The first two count columns give correct decisions by seed. Changes are percentage "
        "points with paired 95% intervals."
    )
    if not grounding:
        note += (
            " The last two columns replace the old reviewer with the new one on the same "
            "three predictions at that generation’s threshold."
        )
        comparisons["updated_guard-previous_consensus"] = "Reviewer on 69"
        comparisons["consensus-legacy_guard"] = "Reviewer on 70"
    yield note
    rows = []
    for key in ("plate", "ring", "planter", "shaft", "complete", "negative"):
        results = summary[key]
        seeds = [
            ", ".join(map(str, results["arms"][arm]["by_seed"])) for arm in ("previous", "network")
        ]
        changes = [interval(results["comparisons"][k]) for k in comparisons]
        rows.append([key.capitalize(), rate(key), results["attempts"], *seeds, *changes])
    yield table(
        ["Group", unknown, "Requests", old + " raw", new + " raw", *comparisons.values()],
        rows,
    )
    if amendments:
        yield "### Paired drawings and targeted questions"
        yield (
            "A paired success needs an exact drawing and a refusal of its negative. "
            "Missing field scores use all 96 omissions, including generic refusals. "
            "A wrong field means an explicit question about a different dimension."
        )
        rows = [
            [
                unknown,
                rate("complete") + " and " + rate("negative"),
                rate("ask_omission"),
                rate("ask_omission"),
            ]
        ]
        for arm, label in labels.items():
            complete = stats["complete"]["arms"][arm]
            missing = stats["omissions"]["arms"][arm]
            rows.append(
                [
                    label,
                    f"{complete['pairs']}/{complete['n']}",
                    *(f"{missing[k]}/{missing['n']}" for k in ("exact", "wrong")),
                ]
            )
        yield table(["Method", "Matched pair", "Correct field", "Wrong field"], rows)
    else:
        yield "### Component swaps and requests for clarification"
        yield (
            "The wall columns require both exchanged fields in both descriptions and the correct "
            "operation lists. The graph columns require two complete exact drawings. A matched pair "
            "requires an exact draft and a refusal of its negative. A generic refusal earns no "
            "missing-field credit."
        )
        rows = [
            [
                unknown,
                rate("shaft"),
                rate("shaft"),
                rate("planter"),
                rate("planter"),
                rate("complete") + " complete, " + rate("negative") + " negative",
                rate("ask_omission"),
                rate("ask_omission"),
            ]
        ]
        for arm, label in labels.items():
            cells = [label]
            for family in ("shaft", "planter"):
                item = stats["twins"][family][arm]
                cells.extend(f"{item[k]}/{item['n']}" for k in ("exchanged", "both"))
            item = stats["complete"]["arms"][arm]
            cells.append(f"{item['pairs']}/{item['n']}")
            item = stats["omissions"]["arms"][arm]
            cells.extend(f"{item[k]}/{item['n']}" for k in ("exact", "wrong"))
            rows.append(cells)
        yield table(
            [
                "Method",
                "Shaft walls",
                "Shaft graphs",
                "Planter side and floor",
                "Planter graphs",
                "Matched pair",
                "Correct field",
                "Wrong field",
            ],
            rows,
        )
    if not grounding:
        yield "### Familiar vocabulary diagnostic"
        yield (
            f"Vocabulary {older} / {newer}, both 0% unknown. Each pair keeps the quantities "
            "unchanged. A paired success needs both an exact design and rejection of the "
            "unsupported alteration. These requests are separate from the primary comparison."
        )
        rows = []
        for arm, label in labels.items():
            if arm in check_familiar.ARMS:
                item = supplemental["groups"]["all"][arm]
                rows.append(
                    [
                        label,
                        count(item),
                        f"{item['unsafe']}/{item['n']}",
                        f"{item['both']}/{item['n']}",
                    ]
                )
        yield table(["Method", "Complete", "Wrong on unsupported", "Both correct"], rows)
    yield "### Review risk and coverage"
    yield (
        "Conditional error divides all incorrect drafts by all returned drafts. A dash means "
        "none returned. Only the unanimous development curves were eligible for selection. "
        "The alternatives are diagnostic."
    )
    for name, keys, curve in [
        ("Development", ("dev_complete", "dev_negative"), "development_curve"),
        ("Fresh", ("complete", "negative"), "fresh_curve"),
    ]:
        ratio = sum(summary[k]["unknown"] for k in keys) / sum(summary[k]["tokens"] for k in keys)
        yield f"**{name}** · vocabulary {newer} · {ratio:.2%} unknown"
        rows = []
        for r in stats[curve]:
            rows.append(
                [
                    r["votes"],
                    r["threshold"],
                    r["correct"],
                    r["positive_errors"],
                    r["negative_errors"],
                    f"{r['returned']}/{r['n']}",
                    f"{r['coverage']:.2%}",
                    "—" if r["risk"] is None else f"{r['risk']:.2%}",
                ]
            )
        yield table(
            [
                "Votes",
                "Minimum",
                "Correct drafts",
                "Wrong on complete",
                "Wrong on negative",
                "Returned / attempted",
                "Returned fraction",
                "Conditional error",
            ],
            rows,
        )
    yield "### Role assignment with supplied measurements"
    yield (
        "Exact counts include every required value, including any withheld. Bound counts "
        "require matching operations. Mean absolute error is conditional on binding. Lengths "
        "are in millimetres, angles in degrees and counts unitless. Clearance is diametral "
        "for shaft and ring assemblies and radial for saucers."
    )
    yield check_dialogue.dimension_tables(
        stats,
        scope=not grounding,
        grounding=grounding and not amendments,
        amendments=amendments and not (retention or subwords),
        retention=retention,
        subwords=subwords,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "root"):
        parser.add_argument(key, type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-74 subword study")
    version.add_argument("--retention", action="store_true", help="Gen-73 balanced revisions")
    version.add_argument("--amendments", action="store_true", help="Gen-72 changed measurements")
    version.add_argument("--grounding", action="store_true", help="Gen-71 matched quantities")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    stats, summary = check_dialogue.recount(
        args.root,
        args.previous,
        args.models,
        scope=not (args.grounding or args.amendments or args.retention or args.subwords),
        grounding=args.grounding,
        amendments=args.amendments,
        retention=args.retention,
        subwords=args.subwords,
    )
    extra = None
    if not (args.grounding or args.amendments or args.retention or args.subwords):
        extra = private_io.read_unique(args.root / "familiar-summary.json")
        rows = private_io.read_unique(args.root / "familiar-evidence.json")
        if check_familiar.totals(rows) != extra["groups"]:
            raise ValueError("inconsistent supplemental counts")
    print(
        "\n\n".join(
            render(
                stats,
                summary,
                extra,
                grounding=args.grounding,
                amendments=args.amendments,
                retention=args.retention,
                subwords=args.subwords,
            )
        )
    )


if __name__ == "__main__":
    main()
