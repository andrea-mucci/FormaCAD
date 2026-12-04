"""Join the two evaluation tracks without counting a source twice."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.corpus import read_rows, digest  # noqa: E402
from cadbench.fixtures import write_json, write_rows  # noqa: E402


def read(p):
    return json.loads(p.read_text())


def require(test, message):
    if not test:
        raise ValueError(message)


def rights(label):
    s = (label or "").lower()
    if "all rights reserved" in s:
        return "reserved"
    if "noncommercial" in s or "non-commercial" in s or "-nc" in s:
        return "noncommercial"
    if "sharealike" in s or "-sa" in s:
        return "share alike"
    if "attribution" in s or "cc by" in s or "cc-by" in s:
        return "attribution"
    return "manual review"


def qualified(row):
    return row["grade"] in ("A", "B") and row.get("both_exports_verified") is True


def indexed(rows):
    result = {(r["source"], r["path"], r["sha256"]): r for r in rows}
    require(len(result) == len(rows), "duplicate source identity")
    return result


def join(name, inventory, baseline, current, recovery):
    data = read_rows(inventory)
    sha = digest(inventory.read_bytes())
    reports = [read(p) for p in (baseline, current, recovery)]
    require(all(r["inventory_sha256"] == sha for r in reports), "inventory mismatch")
    entries = indexed(data)
    old, new, saved = [indexed(r["records"]) for r in reports]
    require(
        old.keys() == new.keys() == entries.keys()
        and saved.keys() == {k for k in entries if k[0] == "freecad"},
        "incomplete pairing",
    )
    # Related families and nominal geometry matches are indivisible evaluation groups.
    family = {r["path"]: r["repository"] + "/" + r["family"] for r in data}
    require(len(family) == len(data), "ambiguous paths")
    parent = {f: f for f in family.values()}

    def group(f):
        while parent[f] != f:
            f = parent[f]
        return f

    for paths in reports[1]["coincident_nominal_groups"] + reports[1]["repeated_document_xml"]:
        roots = sorted({group(family[p]) for p in paths})
        for f in roots[1:]:
            parent[f] = roots[0]
    rows = []
    for key, entry in entries.items():
        a, b = old[key], new[key]
        snap = saved.get(key, {})
        geom = snap.get("status") == "verified"
        if geom:
            require(
                snap["solids"] > 0 and snap["checks"] == 2 * snap["solids"],
                "missing snapshot checks",
            )
        passed = qualified(b)
        if passed:
            exports = b["exports"]
            require(
                {x["format"] for x in exports} == {"cadquery", "freecad"}
                and len(exports) == 2
                and all(x["ok"] and x["passed"] == 1 + len(b["tested_patches"]) for x in exports),
                "missing reimport checks",
            )
        result = b["grade"] if passed else "snapshot" if geom else "unmatched"
        rows.append(
            dict(
                **entry,
                cohort=name,
                group=group(family[entry["path"]]),
                split="evaluation only",
                declared_license=b.get("declared_license", ""),
                rights_review=rights(b.get("declared_license")),
                previous_match=qualified(a),
                result=result,
                static_translation=b["translated"],
                snapshot_verified=geom,
                placed_solids=snap.get("solids", 0) if geom else 0,
                history_scope=b.get("history_scope", ""),
                reference_edits=len(b.get("tested_patches", [])),
                reason="" if passed else b.get("error", "reimport or reference missing"),
                snapshot_reason=snap.get("reason", ""),
            )
        )
    return rows


def attach_edits(rows, report):
    expected = {(r["path"], r["sha256"]): r for r in rows if r["result"] == "B"}
    for record in report["records"]:
        key = record["path"], record["sha256"]
        require(key in expected, "duplicate or unknown edit evidence")
        row = expected.pop(key)
        trials = record["trials"]
        successes = sum(t["passed"] is True for t in trials)
        row["probe_attempts"] = len(trials)
        row["probe_passes"] = successes
        row["probe_result"] = f"{successes}/{len(trials)}"
        row["probe_errors"] = sorted({t["reason"] for t in trials if not t["passed"]})
        if not trials:
            row["probe_errors"].append(record["reason"])
    require(not expected, "missing Grade B edit results")
    require(
        sum(r.get("probe_attempts", 0) for r in rows) == report["attempts"]
        and sum(r.get("probe_passes", 0) for r in rows) == report["passed"],
        "inconsistent edit totals",
    )


def counts(rows):
    n = Counter(r["result"] for r in rows)
    return dict(
        total=len(rows),
        previous=sum(r["previous_match"] for r in rows),
        grade_a=n["A"],
        grade_b=n["B"],
        matched=n["A"] + n["B"],
        b_both_edits=sum(r.get("probe_passes") == r.get("probe_attempts") == 2 for r in rows),
        additional_snapshots=n["snapshot"],
        either=len(rows) - n["unmatched"],
        unmatched=n["unmatched"],
        snapshot_overlap=sum(r["snapshot_verified"] and r["result"] in ("A", "B") for r in rows),
        lost=[r["path"] for r in rows if r["previous_match"] and r["result"] not in ("A", "B")],
        rights_review=dict(Counter(r["rights_review"] for r in rows)),
    )


def dashboard(path, rows, *, pilot=False):
    title = "Community CAD evaluation"
    overview = []
    samples = [
        ("community", "Community development sample"),
        ("printer", "Printer holdout"),
    ]
    note = "Community files guided development. The printer sample came from a separate repository and was held back from tuning."
    if pilot:
        samples[1] = ("printer", "SnakeOilXY development sample")
        samples.append(("tk", "LulzBot TK-0 holdout"))
        note = "The community and SnakeOilXY samples guided development. LulzBot TK-0 was held back from tuning. Arrows compare with the preceding release."
    options = "".join(f"<option>{key}</option>" for key, _ in samples)
    for cohort, label in samples:
        c = counts([r for r in rows if r["cohort"] == cohort])
        overview.append(f"""<article><strong>{label} · {c["total"]} files</strong>
        <h2>{c["previous"]} → {c["matched"]} graded reconstructions</h2>
        {c["grade_a"]} Grade A · {c["grade_b"]} Grade B · {c["additional_snapshots"]} additional snapshots · {c["unmatched"]} unmatched<br>
        Both generated edits passed for {c["b_both_edits"]} of {c["grade_b"]} Grade B files.</article>""")
    body = []
    for r in rows:
        cells = [
            r["cohort"],
            r["source"],
            r["path"],
            r["result"],
            r.get("probe_display", r.get("probe_result", "—")),
            r["placed_solids"] or "—",
            r["declared_license"] or "Review",
            " · ".join(
                filter(
                    None,
                    [
                        r["reason"] or r["history_scope"],
                        *r.get("probe_errors", []),
                        r["snapshot_reason"],
                    ],
                )
            )
            or "Verified",
        ]
        body.append("<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in cells) + "</tr>")
    path.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""
        + title
        + """</title><style>
body{font:16px/1.5 system-ui;color:#182f3e;margin:3vw;background:#f6fafb}h1{letter-spacing:-.04em;margin-bottom:0}p{max-width:84ch}table{width:100%;border-collapse:collapse;background:white;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #d5e2e5;vertical-align:top;overflow-wrap:anywhere}th{position:sticky;top:0;background:#15374a;color:white}td:nth-child(4){font-weight:bold;color:#14615c}input,select,output{font:inherit;padding:7px;margin:4px 8px 18px 0}input{width:22em;max-width:85%}section{overflow:auto;max-height:68vh}caption{text-align:left;font-weight:bold;padding:10px}
.overview{display:flex;flex-wrap:wrap;gap:1em;margin:1.4em 0}article{background:white;padding:1.2em;border-top:4px solid #14615c;flex:1 1 340px}h2{font-size:1.25em;margin:.4em 0}td:nth-child(3){min-width:15em}td:last-child{min-width:18em}output{display:inline-block}
</style><main><h1>"""
        + title
        + """</h1><div class="overview">"""
        + "".join(overview)
        + """</div><p>Each row counts one source. Grade A includes independently checked edits. Grade B matches saved geometry and both reimports. A snapshot preserves placed solids without recovering their construction history. The B edits column shows how many of two generated changes agreed across formats. A nominal match can fail these edits. The solids column counts verified snapshot instances, including overlap with graded files.</p>
<p>"""
        + note
        + """ All records are for evaluation only. License labels are unverified document metadata.</p>
<label>Find <input id="query" type="search" placeholder="Path, license or failure reason"></label>
<label>Sample <select id="sample"><option value="">All</option>"""
        + options
        + """</select></label>
<label>Result <select id="result"><option value="">All</option><option>A</option><option>B</option><option>snapshot</option><option>unmatched</option></select></label><output id="totals" aria-live="polite"></output>
<section><table><thead><tr><th>Sample</th><th>Format</th><th>Source path</th><th>Result</th><th>B edits</th><th>Solids</th><th>File license</th><th>Evidence and blockers</th></tr></thead><tbody>"""
        + "".join(body)
        + """</tbody></table></section></main>
<script>
const el=id=>document.getElementById(id);
function update(){let n=0,g=0,s=0;for(const row of document.querySelectorAll('tbody tr')){
const a=row.cells[0].textContent,b=row.cells[3].textContent;
row.hidden=!!((el('sample').value&&el('sample').value!==a)||(el('result').value&&el('result').value!==b)||!row.textContent.toLowerCase().includes(el('query').value.toLowerCase()));
if(!row.hidden){n++;g+=Number(b==='A'||b==='B');s+=Number(b==='snapshot')}}
el('totals').textContent=n+(n===1?' file':' files')+' · '+g+' graded · '+s+(s===1?' additional snapshot':' additional snapshots')}
document.addEventListener('input',update);update()
</script></html>"""
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard", type=Path)
    published = ROOT / "results/phase1-community"
    p.add_argument(
        "--reports", type=Path, default=published, help="directory with new reports and edit trials"
    )
    p.add_argument("--recovery", type=Path, default=ROOT / "results/phase1-recovery")
    a = p.parse_args()
    out = a.reports
    prior = ROOT / "results/phase1-corpus"
    saved = a.recovery
    community = join(
        "community",
        prior / "inventory.jsonl",
        prior / "report.json",
        out / "report.json",
        saved / "report.json",
    )
    holdout = join(
        "printer",
        published / "holdout.jsonl",
        published / "holdout-baseline.json",
        out / "holdout-report.json",
        saved / "holdout.json",
    )
    attach_edits(community, read(out / "edits.json"))
    attach_edits(holdout, read(out / "holdout-edits.json"))
    rows = community + holdout
    old = {r["sha256"] for r in read_rows(ROOT / "results/sources/inventory.jsonl")}
    require(len({r["sha256"] for r in rows} - old) == len(rows), "duplicate or overlapping bytes")
    require(all(r["training_approved"] is False for r in rows), "unexpected training permission")
    report = {
        name: counts(sample)
        for name, sample in [
            ("community", community),
            ("community_freecad", [r for r in community if r["source"] == "freecad"]),
            ("community_cadquery", [r for r in community if r["source"] == "cadquery"]),
            ("printer", holdout),
        ]
    }
    write_rows(out / "evaluation.jsonl", rows)
    write_json(out / "comparison.json", report)
    if a.dashboard:
        dashboard(a.dashboard, rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
