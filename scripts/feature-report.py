"""Render the 328 placement and machining trials as an offline comparison."""

import argparse
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
NAMES = {
    "position-plus": "Absolute X/Y",
    "relative-plus": "Offsets and symmetry",
    "seat": "Machined holes",
}
SPLITS = {
    "order": "Reordered fields",
    "wording": "Alternate wording",
    "fresh": "Separate AI prompts",
}


def rows(key):
    return list(map(json.loads, (ROOT / key).read_text().splitlines()))


def data():
    for name in NAMES:
        records = rows(name + "/scores.jsonl")
        targets = (
            records
            if name == "position-plus"
            else rows("seat/trials.jsonl")
            if name == "seat"
            else rows("relative/trials.jsonl") + rows("relative-plus/fresh.jsonl")
        )
        by_id = {r["id"]: r for r in targets}
        if len(by_id) != len(records) or len({r["id"] for r in records}) != len(records):
            raise ValueError("incomplete trials")
        for row in records:
            target = by_id[row["id"]]
            new = row.get("new", row)
            old = row.get("old", row.get("original"))
            pred = new["prediction"]
            yield dict(
                model=name,
                split=row["split"],
                id=row["id"],
                prompt=target["prompt"],
                target=target["request"],
                prediction=pred,
                error=new.get("error") or new.get("nominal_error") or new.get("edited_error"),
                previous=old["both"] if old else None,
                matched=new["both"],
                exact=new["exact"],
                status="rejected" if pred is None else "warning" if pred["warnings"] else "clear",
            )


def render(out):
    records = list(data())
    table = []
    cards = []

    def code(v):
        return escape(json.dumps(v, indent=2, ensure_ascii=False))

    for model, label in NAMES.items():
        groups = json.loads((ROOT / model / "summary.json").read_text())["groups"]
        for split, title in SPLITS.items():
            g = [r for r in records if r["model"] == model and r["split"] == split]
            if not g:
                continue
            n = len(g)
            a = sum(r["matched"] for r in g)
            count = sum(r["status"] == "clear" for r in g)
            ref = groups[split]
            if ref["total"] != n or ref.get("new", ref)["both"] != a:
                raise ValueError("report mismatch")
            prev = "—" if model == "seat" else str(sum(r["previous"] for r in g))
            table.append(
                f"<tr><td>{label}</td><td>{title}</td><td>{n}</td><td>{prev}</td><td><strong>{a}</strong> ({100 * a / n:.1f}%)</td><td>{count}</td></tr>"
            )
    for r in records:
        hit = "match" if r["matched"] else "miss"
        status = r["status"]
        label = {"clear": "No warning", "warning": "Review warning", "rejected": "No proposal"}[
            status
        ]
        pred = r["prediction"]
        message = r["error"] or (" · ".join(pred["warnings"]) if pred else "")
        prior = {
            None: "No baseline",
            True: "Previous model matched",
            False: "Previous model missed",
        }[r["previous"]]
        exact = "Exact assignment" if r["exact"] else "Assignment differed or failed"
        cards.append(f'''<details data-model="{r["model"]}" data-split="{r["split"]}" data-hit="{hit}" data-status="{status}"><summary><b>{hit.upper()}</b> · {NAMES[r["model"]]} · {escape(r["id"])} · {label}</summary>
<p>{escape(r["prompt"])}</p><p>{prior} · {exact}</p><p class="warning">{escape(str(message))}</p>
<section><div><strong>Reference and test edit</strong><pre>{code(r["target"])}</pre></div><div><strong>Prediction and measurement assignments</strong><pre>{code(pred)}</pre></div></section></details>''')

    def options(d):
        return "".join(f'<option value="{k}">{v}</option>' for k, v in d.items())

    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CAD geometry benchmark</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:4vw;background:#f1f5f5;color:#193548;font:16px/1.5 system-ui}h1{font-size:clamp(30px,5vw,54px);letter-spacing:-.045em;margin:.2em 0;line-height:1.1}p{max-width:80ch}small,b{color:#006c60;font-weight:bold}small{letter-spacing:.12em}.warning,[data-hit=miss] b{color:#963c1b}table{width:100%;border-collapse:collapse;background:white;text-align:right}th,td{padding:10px;border-bottom:1px solid #d4dfe0;white-space:nowrap}th{background:#17384d;color:white}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}.scroll{overflow:auto}label{display:inline-grid;font-weight:600;margin:4px}select,input{font:inherit;font-weight:400;padding:.45em;border:1px solid #91aab4;border-radius:5px}output{display:block;margin:15px 0}details{padding:14px;background:white;border:1px solid #d4dfe0;border-radius:8px;margin:7px 0}summary{cursor:pointer}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}pre{overflow:auto;background:#edf3f4;padding:15px;max-height:420px}@media(max-width:640px){section{display:block}}
</style><small>CAD MODEL EVALUATION</small><h1>Does the design survive the edit?</h1>
<p>A match requires the requested geometry at the original dimensions and after one parameter change. Counts include rejected requests. The previous and current models use the same targets within each row. Machining is new.</p>
<div class="scroll"><table><thead><tr><th>Task</th><th>Language</th><th>Trials</th><th>Previous matches</th><th>Current matches</th><th>No warning</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>Separate AI prompts were reserved until each expanded model was frozen. Earlier wording sets informed development. No human responses are included. Warnings describe uncertainty in the interpretation. Every proposed part still needs review.</p>
<h2>Inspect the requests</h2>
<label>Task<select id="model"><option value="">All tasks</option>MODELS</select></label>
<label>Language<select id="split"><option value="">All descriptions</option>SPLITS</select></label>
<label>Result<select id="hit"><option value="">All outcomes</option><option value="match">Matched</option><option value="miss">Missed</option></select></label>
<label>Review<select id="status"><option value="">All decisions</option><option value="warning">Warning</option><option value="clear">No warning</option><option value="rejected">No proposal</option></select></label>
<label>Search<input id="query" type="search" placeholder="Word or request ID"></label><output aria-live="polite"></output>CARDS
<script>
const el=id=>document.getElementById(id),rows=Array.from(document.querySelectorAll('details'),e=>[e,e.textContent.toLowerCase()]);
function update(){let n=0,h=0;for(const [e,t] of rows){e.hidden=['model','split','hit','status'].some(k=>el(k).value&&e.dataset[k]!==el(k).value)||!t.includes(el('query').value.trim().toLowerCase());if(!e.hidden){n++;h+=e.dataset.hit==='match'}}document.querySelector('output').textContent=n+' requests shown · '+h+' matched both states'}
document.addEventListener('input',update);update()
</script></html>"""
    out.write_text(
        html.replace("TABLE", "".join(table))
        .replace("MODELS", options(NAMES))
        .replace("SPLITS", options(SPLITS))
        .replace("CARDS", "".join(cards))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
