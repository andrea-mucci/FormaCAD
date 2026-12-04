"""Build a self-contained explorer of the language benchmark's recorded decisions."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "blind": "Fresh descriptions",
    "challenge": "Earlier hand-written set",
    "wording": "Alternate wording",
    "test": "Unseen combinations",
    "dimensions": "New dimensions",
    "unsupported": "Needs clarification or outside scope",
}
OUTCOMES = {
    "correct": "Accepted correctly",
    "wrong": "Accepted incorrectly",
    "held": "Clarification requested",
}


def outcome(row):
    if not row["v2"]["accept"]:
        return "held"
    return "correct" if row["tokens"] is not None and row["matches"]["v2"] else "wrong"


def check(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected nonempty scores with distinct IDs")
    for r in rows:
        negative = r["split"] == "unsupported"
        if (
            r["split"] not in LABELS
            or negative != (r["tokens"] is None)
            or type(r["v2"]["accept"]) is not bool
        ):
            raise ValueError("invalid decision or target for " + r["id"])
        for k in ("v1", "retrieval", "v2"):
            match = (r["matches"] or {}).get(k)
            if (negative and match is not None) or (not negative and type(match) is not bool):
                raise ValueError("invalid match for " + r["id"])


def fraction(a, n):
    return f"{a}/{n} <small>{100 * a / n:.1f}%</small>" if n else "—"


def summary(rows):
    lines = []
    for split, label in LABELS.items():
        group = [r for r in rows if r["split"] == split]
        n = len(group)
        if not n:
            continue
        c = Counter(map(outcome, group))
        accepted = n - c["held"]
        neg = split == "unsupported"
        raw = [
            "—" if neg else fraction(sum(r["matches"][k] for r in group), n)
            for k in ("v1", "retrieval", "v2")
        ]
        cells = [
            *raw,
            fraction(accepted, n),
            str(c["held"]),
            str(c["wrong"]),
            "—" if neg else fraction(c["correct"], accepted),
        ]
        lines.append(
            f"<tr><th scope=row>{label}<small>{n} requests</small></th>"
            + "".join(f"<td>{v}</td>" for v in cells)
            + "</tr>"
        )
    return "".join(lines)


def display(value):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    return escape(str(value))


def recipe(tokens):
    return display(" ".join(tokens)) if tokens else "No recipe"


def details(r):
    v = r["v2"]
    status = outcome(r)
    neg = r["tokens"] is None
    confidence = v.get("confidence")
    score = f"{confidence:.4g}" if isinstance(confidence, (float, int)) else "Unavailable"
    rows = []
    for name, key, value in [
        ("Reference", None, r["tokens"]),
        ("Original model", "v1", r["v1"]),
        ("Nearest prompt", "retrieval", r["retrieval"]),
        ("New model", "v2", v["tokens"]),
    ]:
        match = "—" if neg or key is None else ("Both matched" if r["matches"][key] else "Missed")
        code = "No target" if neg and key is None else recipe(value)
        rows.append(
            f"<tr><th scope=row>{name}</th><td><code>{code}</code></td><td>{match}</td></tr>"
        )
    extra = ""
    if r.get("values"):
        slots = " · ".join(f"@{i} = {display(value)} mm" for i, value in enumerate(r["values"]))
        extra += f"<p><b>Dimensions in mention order</b><br>{slots}</p>"
    if not neg and "seen_family" in r and "seen_text" in r:
        family = "Seen" if r["seen_family"] else "Unseen"
        wording = "seen" if r["seen_text"] else "unseen"
        extra += (
            f"<p>{family} operation combination · {wording} normalized text in fitting data</p>"
        )
    for title, key in [("Interpretation", "operations"), ("Checks and clarification", "issues")]:
        if v.get(key):
            items = "".join(f"<li>{display(x)}</li>" for x in v[key])
            extra += f"<h3>{title}</h3><ul>{items}</ul>"
    for title, key in [
        ("Requested edit", "edit_request"),
        ("Why no target was assigned", "reason"),
    ]:
        if r.get(key):
            extra += f"<p><b>{title}</b><br>{display(r[key])}</p>"
    if neg:
        result = "No target"
        category = "negative"
    else:
        hit = r["matches"]["v2"]
        result = "Both shapes matched" if hit else "Shape mismatch or rejection"
        category = (
            ("both" if hit else "lost") if r["matches"]["v1"] else ("gained" if hit else "neither")
        )
    return f'''<details data-split="{r["split"]}" data-status="{status}" data-match="{category}">
<summary><span class="tag {status}">{OUTCOMES[status]}</span>
<b>{display(r["id"])}</b> · {LABELS[r["split"]]} · {result}
<span class="prompt">{display(r["prompt"])}</span></summary>
<div class="inside"><p>New model confidence score &nbsp; <b>{score}</b></p>{extra}
<div class="scroll"><table><thead><tr><th>Source</th><th>Recipe</th><th>Shape check</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></div></details>'''


def cards(rows):
    answer = []
    for split in ("blind", "wording", "unsupported"):
        group = [r for r in rows if r["split"] == split]
        n = len(group)
        if not n:
            continue
        if split == "unsupported":
            count = sum(outcome(r) == "held" for r in group)
            caption = f"flagged for clarification · {n - count} incorrectly accepted"
        else:
            count = sum(r["matches"]["v2"] for r in group)
            before = sum(r["matches"]["v1"] for r in group)
            caption = f"matched both shapes · original model {before}/{n}"
        answer.append(f"<article>{LABELS[split]}<strong>{count}/{n}</strong>{caption}</article>")
    return "".join(answer)


def render(root, out):
    rows = [json.loads(s) for s in (root / "scores.jsonl").read_text().splitlines()]
    check(rows)
    order = {s: i for i, s in enumerate(LABELS)}
    rows.sort(
        key=lambda r: (
            order[r["split"]],
            {"wrong": 0, "held": 1, "correct": 2}[outcome(r)],
            r["id"],
        )
    )
    splits = "".join(
        f'<option value="{k}">{v}</option>'
        for k, v in LABELS.items()
        if any(r["split"] == k for r in rows)
    )
    statuses = "".join(f'<option value="{k}">{v}</option>' for k, v in OUTCOMES.items())
    html = TEMPLATE.replace("<!--cards-->", cards(rows)).replace("<!--table-->", summary(rows))
    html = html.replace("<!--splits-->", splits).replace("<!--statuses-->", statuses)
    out.write_text(html.replace("<!--rows-->", "\n".join(map(details, rows))), encoding="utf-8")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CAD language benchmark</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f6;color:#17313c;font:16px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:38px 4vw 72px}header{border-top:4px solid #12685e;padding-top:15px}
.eyebrow{font-size:.8rem;letter-spacing:.12em;color:#116258;font-weight:750}
h1,h2{line-height:1.14;letter-spacing:-.035em}h1{font-size:clamp(2rem,4.5vw,3.6rem);max-width:930px;margin:.28em 0}
h2{font-size:1.65rem;margin:1.65em 0 .4em}h3{font-size:1rem;margin-bottom:.1em}ul{margin-top:.2em}
p{max-width:86ch}.cards{display:flex;flex-wrap:wrap;gap:14px;margin:1.6rem 0}
article{flex:1 1 250px;padding:20px;background:#173b46;color:white;border-radius:10px;font-size:.93rem}
strong{display:block;font-size:2.2rem;line-height:1.35;color:#9bf0d3;letter-spacing:-.04em}
.scroll{overflow:auto;border-radius:8px}table{border-collapse:collapse;background:white;width:100%;font-size:.92rem;font-variant-numeric:tabular-nums}
td,th{padding:11px 14px;text-align:right;vertical-align:top;border-bottom:1px solid #dbe4e2}
th:first-child{text-align:left}thead th{background:#193b47;color:white;white-space:nowrap}
.overview td:nth-child(4){background:#e3f2ed;font-weight:bold}.overview td:nth-child(7){color:#922c1f;font-weight:bold}
small{display:block;font-size:.83rem;font-weight:normal;color:#445d66}
.filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}
label{font-size:.87rem;font-weight:650}select,input,button{font:inherit;padding:9px;border:1px solid #91a8ac;background:white;color:#17313c;border-radius:6px}
select,input{display:block;width:100%;margin-top:5px;font-weight:400}button{cursor:pointer;padding:4px 10px;font-size:.88rem}
.tools{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:18px 0}
details{background:white;border:1px solid #d6e1e0;margin:9px 0;border-radius:9px;overflow-wrap:anywhere}
summary{padding:15px;cursor:pointer;font-size:.89rem}.prompt{display:block;margin-top:9px;font-size:1rem}
.tag{display:inline-block;padding:3px 9px;font-weight:650;margin-right:8px;border-radius:5px}
.correct{background:#d5f0e7;color:#075345}.wrong{background:#ffe4db;color:#8c2818}.held{background:#fff0c5;color:#694701}
.inside{padding:0 16px 18px;border-top:1px solid #dbe4e2}.inside td,.inside th{text-align:left}
code{white-space:nowrap}output{font-weight:650}details[hidden]{display:none}
</style></head><body><main>
<header><div class="eyebrow">EDITABLE CAD &nbsp; / &nbsp; LANGUAGE BENCHMARK</div>
<h1>Which requests did the model understand?</h1>
<p>A correct design must match the reference before and after a parameter change. A separate decision determines whether to accept the interpretation or ask for clarification.</p></header>
<section class="cards" aria-label="Selected results"><!--cards--></section>
<h2>Accuracy and clarification by test set</h2>
<p>The first three columns after the sample count score every candidate, including those withheld for review. Coverage is the fraction accepted by the new system. Accepted accuracy uses only accepted requests with a reference. A dash means the metric does not apply.</p>
<div class="scroll overview" tabindex="0" role="region" aria-label="Benchmark comparison"><table><thead><tr>
<th>Sample</th><th>Original model</th><th>Nearest prompt</th><th>New model</th><th>Coverage</th><th>Ask</th><th>Wrong accepts</th><th>Accepted accuracy</th>
</tr></thead><tbody><!--table--></tbody></table></div>
<p>Requests outside the supported task have no unique reference here. Accepting one counts as an error. Matching these software checks does not establish physical printability. The fresh descriptions and earlier hand-written set are separate tests.</p>
<h2>Inspect individual decisions</h2>
<p>Expand a request to see the recipes, edit and recorded checks. Confidence is the lowest score assigned to any selected operation or dimension reference, including unused positions. Even high scores can be misleading on unfamiliar language.</p>
<div class="filters">
<label>Test set<select id="split"><option value="">All sets</option><!--splits--></select></label>
<label>Decision<select id="status"><option value="">All decisions</option><!--statuses--></select></label>
<label>Candidate comparison<select id="match"><option value="">All candidates</option><option value="miss">New model missed</option><option value="hit">New model matched</option><option value="gained">Only new model matched</option><option value="lost">Only original matched</option><option value="both">Both models matched</option><option value="neither">Neither model matched</option><option value="negative">No target</option></select></label>
<label>Find text<input id="query" type="search" placeholder="ID, wording or operation"></label></div>
<div class="tools"><output aria-live="polite"></output><button id="clear" type="button">Clear filters</button></div>
<section aria-label="Individual decisions"><!--rows--></section></main>
<script>
const el=id=>document.getElementById(id), fields=['split','status','match','query'];
const items=Array.from(document.querySelectorAll('details'),d=>[d,d.textContent.toLowerCase()]);
function update(){
 let count=0,wrong=0,held=0;
 const split=el('split').value,status=el('status').value,match=el('match').value,q=el('query').value.trim().toLowerCase();
 for(const [d,text] of items){
  const m=d.dataset.match,s=d.dataset.status;
  const ok=!match||m===match||(match==='hit'&&['both','gained'].includes(m))||(match==='miss'&&['lost','neither'].includes(m));
  d.hidden=!(ok&&(!split||split===d.dataset.split)&&(!status||status===s)&&text.includes(q));
  if(!d.hidden){count++;wrong+=s==='wrong';held+=s==='held'}
 }
 document.querySelector('output').textContent=count+' shown · '+held+' for clarification · '+wrong+' incorrectly accepted';
}
for(const id of fields)el(id).addEventListener('input',update);
el('clear').addEventListener('click',()=>{for(const id of fields)el(id).value='';update()});
update();
</script></body></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=ROOT / "results/language")
    args = p.parse_args()
    render(args.results, args.output)
