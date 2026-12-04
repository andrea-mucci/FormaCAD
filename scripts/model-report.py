"""Render the measured pilot predictions as an offline inspection page."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path


def render(root, out):
    report = json.loads((root / "model.json").read_text())
    raw = (root / "synthetic-pairs.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["pairs_sha256"]:
        raise ValueError("dataset changed")
    data = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    rows = list(map(json.loads, (root / "predictions.jsonl").read_text().splitlines()))
    labels = {
        "test": "Unseen families",
        "interpolation": "New dimensions",
        "train": "Training examples",
    }
    chart = []
    history = report["history"]
    ceiling = max(x[k]["loss"] for x in history for k in ("train", "validation"))

    def x(e):
        return 55 + 625 * (e - 1) / max(1, len(history) - 1)

    def y(v):
        return 195 - 165 * v / ceiling

    for i in range(5):
        value = ceiling * i / 4
        chart.append(
            f'<line x1="55" x2="680" y1="{y(value)}" y2="{y(value)}" stroke="#d8e4eb"/><text x="45" y="{y(value) + 5}" text-anchor="end">{value:.2f}</text>'
        )
    for key, color in [("train", "#036965"), ("validation", "#a24d08")]:
        points = " ".join(f"{x(e['epoch'])},{y(e[key]['loss'])}" for e in history)
        chart.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>')
    best = x(report["selected_epoch"])
    chart.append(
        f'<path d="M{best} 20V195" stroke="#14283a" stroke-dasharray="4 4"/><text x="55" y="218">Epoch 1</text><text x="680" y="218" text-anchor="end">{len(history)}</text>'
    )
    table = []
    examples = []
    final = list(map(json.loads, (root / "last-predictions.jsonl").read_text().splitlines()))
    if [r["id"] for r in final] != [r["id"] for r in rows]:
        raise ValueError("different evaluation rows")
    for stage, stats_source, rows in [
        ("Selected", report, rows),
        ("Final", report["final_epoch_diagnostic"], final),
    ]:
        for split, label in labels.items():
            for task in ("design", "edit"):
                group = [r for r in rows if r["split"] == split and r["task"] == task]
                stats = stats_source["generation"][split + "_" + task]
                if len(group) != stats["total"] or any(
                    sum(r[k] for r in group) != stats[k]
                    for k in ("syntax", "solid", "geometry", "exact", "literal_exact")
                ):
                    raise ValueError("prediction counts differ")
                baseline = stats["literal_exact"] if task == "edit" else "—"
                table.append(
                    f"<tr><td>{stage}</td><td>{label}</td><td>{task}</td><td>{len(group)}</td><td>{stats['syntax']}</td><td>{stats['solid']}</td><td><b>{stats['geometry']}</b></td><td>{stats['exact']}</td><td>{baseline}</td></tr>"
                )
        for r in sorted(rows, key=lambda r: list(labels).index(r["split"])):
            target = data[r["id"]]
            status = (
                "Matched" if r["geometry"] else "Wrong shape" if r["solid"] else "No verified solid"
            )
            examples.append(
                f'''<details data-stage="{stage}" data-split="{r["split"]}" data-task="{r["task"]}" data-match="{int(r["geometry"])}"><summary>{stage} · {escape(r["id"])} · {labels[r["split"]]} · {r["task"]} · {status}</summary><h3>Prompt</h3><pre>{escape(target["prompt"])}</pre><p>{escape(str(r.get("error", "Geometry matched under the static importer.")))}</p><div class="pair"><div><h3>Model prediction</h3><pre>{escape(r["prediction"])}</pre></div><div><h3>Verified target</h3><pre>{escape(target["completion"])}</pre></div></div></details>'''
            )
    binding = json.loads((root / "binding.json").read_text())["groups"]
    known = [binding["interpolation_" + k] for k in ("design", "edit")]
    seen = sum(r["total"] for r in known)
    repaired = sum(r["geometry"] for r in known)
    baseline = sum(r["template_exact"] for r in known)
    unknown = sum(binding["test_" + k]["total"] for k in ("design", "edit"))
    recognized = sum(binding["test_" + k]["recognized"] for k in ("design", "edit"))
    out.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CAD language model pilot</title>
<style>
body{{font:16px/1.55 system-ui;color:#183146;background:#f6f9fb;max-width:1100px;margin:3em auto;padding:0 4vw}}h1,h2{{line-height:1.2;letter-spacing:-.03em}}h1{{font-size:clamp(2em,5vw,3.2em);margin:.3em 0}}p{{max-width:80ch}}section,details{{background:white;border:1px solid #dae5ea;border-radius:10px;padding:1em;margin:1em 0}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse;text-align:right}}td,th{{padding:.6em;border-bottom:1px solid #dae5ea}}td:first-child,th:first-child{{text-align:left}}svg{{max-width:700px;width:100%;font:14px system-ui}}summary{{cursor:pointer;font-weight:600}}pre{{background:#f1f6f8;padding:1em;white-space:pre-wrap;overflow-wrap:anywhere}}.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:1em}}select{{font:inherit;padding:.4em;margin:4px}}strong,b{{color:#036965}}
</style><main><strong>PHASE 1 &nbsp; / &nbsp; LOCAL CPU EXPERIMENT</strong><h1>Can the model build the requested shape?</h1>
<p>A randomly initialized decoder with {report["parameters"]:,} parameters trained on {report["rows"]["train"]} synthetic prompts. Each prediction uses greedy decoding with one attempt. The evaluator reads a restricted CadQuery subset as data. Never run unreviewed predictions.</p>
<section><h2>Generated programs</h2><p>Validation loss selected epoch {report["selected_epoch"]}. Epoch {report["epochs"]} is included to show what further training changed. Both checkpoints received the same prompts.</p><table><thead><tr><th>Checkpoint</th><th>Sample</th><th>Task</th><th>Trials</th><th>Parsed¹</th><th>Solid</th><th>Shape match</th><th>Exact text</th><th>Rule²</th></tr></thead><tbody>{"".join(table)}</tbody></table>
<p>¹ Completed output that parses as Python. A solid must also rebuild under the static importer. Shape matches compare that solid with the target in its original coordinates. Training examples are a diagnostic subset.</p>
<p>² A separate rule replaces the requested assignment in the supplied starting program. This column counts exact matches for the fixed edit wording.</p></section>
<section><h2>What happens when dimensions come directly from the prompt?</h2><p>After inspecting errors, we learned exact wording patterns from fitting examples and replaced only the numeric declarations in final-epoch predictions. On new dimensions in familiar families, <strong>{repaired}/{seen} matched geometry</strong>. Reusing a matching training template with the same substitution reproduced {baseline}/{seen} targets exactly.</p><p>The wording rule recognized {recognized}/{unknown} prompts from unseen families. These exploratory results depend on fixed phrasing and are separate from the raw model scores above.</p></section>
<section><h2>Learning curve</h2><p>Mean loss per target token with the correct preceding tokens supplied. Lower is better. The dashed line marks epoch {report["selected_epoch"]}, selected by validation loss.</p><strong>Training</strong> &nbsp; <b style="color:#a24d08">Validation</b><br><svg viewBox="0 0 715 235" role="img" aria-label="Training and validation loss by epoch">{"".join(chart)}</svg></section>
<h2>Inspect predictions</h2><label>Checkpoint <select id="stage"><option>Selected</option><option>Final</option><option value="">Both</option></select></label><label>Sample <select id="split"><option value="">All</option>{"".join(f'<option value="{k}">{v}</option>' for k, v in labels.items())}</select></label>
<label>Task <select id="task"><option value="">All</option><option>design</option><option>edit</option></select></label>
<label>Geometry <select id="match"><option value="">All</option><option value="1">Matched</option><option value="0">Unverified or different</option></select></label> <output></output>
{"".join(examples)}</main><script>
const filters=Array.from(document.querySelectorAll('select'));
function update(){{let n=0;for(const row of document.querySelectorAll('details')){{row.hidden=filters.some(f=>f.value&&row.dataset[f.id]!==f.value);if(!row.hidden)n++}}document.querySelector('output').textContent=n+' examples'}}
document.addEventListener('change',update);update()
</script></html>""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(a.results, a.output)
