"""Offline explorer for paired hybrid model evaluation."""

from html import escape
from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.hybrid_eval import RESULTS, admitted, index, read, rows  # noqa: E402

LABELS = {
    "test": "Unseen combinations",
    "challenge": "Hand-written prompts",
    "wording": "Alternate wording",
    "dimensions": "New dimensions",
    "validation": "Validation",
}
METHODS = {
    "constrained": "Constrained model",
    "independent": "Independent predictions",
    "retrieval": "Nearest prompt",
}


def render(root, out, runs=None):
    request_file = runs / "hybrid.jsonl" if runs else root / "requests.jsonl"
    requests = index(admitted(request_file.read_bytes(), read(root / "review.json")))
    report = read(runs / "hybrid-scores/summary.json" if runs else root / "scores.json")
    model = read(runs / "hybrid-model/report.json" if runs else root / "model.json")
    scores = index(rows(runs / "hybrid-scores/scores.jsonl" if runs else root / "scores.jsonl"))
    if set(scores) != {k for k, r in requests.items() if r["split"] != "train"}:
        raise ValueError("incomplete evaluation")
    cards = []
    table = []
    examples = []
    for split, label in LABELS.items():
        group = [s for s in scores.values() if s["split"] == split]
        n = len(group)
        if n != report[split]["total"]:
            raise ValueError("changed split")
        hits = report[split]["constrained"]["both"]
        if split in ("test", "challenge"):
            cards.append(
                f"<article>{label}<strong>{hits}/{n}</strong>{100 * hits / n:.1f}% matched both shapes</article>"
            )
        for method, name in METHODS.items():
            stats = report[split][method]
            if any(
                sum(s["results"][method][key] for s in group) != value
                for key, value in stats.items()
            ):
                raise ValueError("score mismatch")
            table.append(
                f"<tr><td>{label}</td><td>{name}</td><td>{n}</td>"
                + "".join(
                    f"<td>{stats[k]}</td>"
                    for k in ("grammar", "valid_solid", "nominal", "both", "exact")
                )
                + "</tr>"
            )
        for s in group:
            r = requests[s["id"]]
            predictions = []
            for method, name in METHODS.items():
                result = s["results"][method]
                reason = result.get("reason") or result.get("proof", "")
                status = "Both shapes matched" if result["both"] else "Mismatch or rejection"
                predictions.append(
                    f"<tr><td>{name}</td><td><code>{escape(' '.join(result['tokens']))}</code></td><td>{status}<br><small>{escape(str(reason))}</small></td></tr>"
                )
            slots = " · ".join(f"@{i} = {v} mm" for i, v in enumerate(r["values"]))
            passed = s["results"]["constrained"]["both"]
            status = "Matched" if passed else "Missed"
            examples.append(
                f'''<details data-split="{split}" data-status="{status}"><summary><b>{status}</b> &nbsp; {r["id"]} · {label} · {escape(r["family"])}</summary><p>{escape(r["prompt"])}</p><p>{slots}</p><p>Requested edit — {escape(r["edit_request"])}</p><p>Target recipe &nbsp; <code>{escape(" ".join(r["tokens"]))}</code></p><div class="scroll"><table><tbody>{"".join(predictions)}</tbody></table></div></details>'''
            )
    options = "".join(f'<option value="{k}">{v}</option>' for k, v in LABELS.items())
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hybrid CAD benchmark</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui;background:#f4f7f8;color:#193045;margin:0}main{max-width:1140px;margin:3em auto;padding:0 4vw}h1,h2{letter-spacing:-.035em;line-height:1.12}h1{font-size:clamp(32px,5vw,54px);margin:.25em 0}h2{margin-top:1.6em}p{max-width:86ch}.eyebrow{color:#00685e;letter-spacing:.1em;font-size:13px;font-weight:bold}.cards{display:flex;flex-wrap:wrap;gap:1em;margin:2em 0}article{background:#13344a;color:white;padding:22px;flex:1 1 240px;border-radius:12px}article strong{display:block;font-size:39px;color:#83e2c6}table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px 12px;border-bottom:1px solid #dbe5e8;text-align:right}th{background:#18374b;color:white}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}tr:nth-child(3n+1) td{border-top:2px solid #9db5c0}tr:nth-child(3n+1) td:nth-child(7){font-weight:bold;color:#00685e}.scroll{overflow:auto}select,input{font:inherit;padding:.45em;margin:4px;max-width:100%}details{margin:8px 0;background:white;border-radius:7px;padding:12px}summary{cursor:pointer}b{color:#00685e}details[data-status=Missed] b{color:#923f14}code{white-space:nowrap;font-size:14px}output{display:block;margin:1em 0}small{color:#405769}details td{text-align:left}
</style><main><div class="eyebrow">CAD EXPERIMENT &nbsp; / &nbsp; OPERATION AND DIMENSION PREDICTION</div><h1>Does the part still match after an edit?</h1>
<p>The network chooses operations and references to measured dimensions. The compiler supplies the geometry and fixed placement rules. A match requires agreement with the reference before and after one explicit parameter change.</p><div class="cards">CARDS</div>
<p>Fitting used FIT project-authored prompts. Validation selected epoch EPOCH. The unseen combinations use familiar operations in new arrangements. The hand-written set changes the language and order. All requests stay within the same restricted design space.</p>
<h2>Results by method</h2><div class="scroll"><table><thead><tr><th>Sample</th><th>Method</th><th>Trials</th><th>Grammar valid</th><th>Valid solid</th><th>Nominal match</th><th>Both match</th><th>Exact recipe</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>Independent predictions use the same network scores without joint grammar constraints. Nearest prompt copies a fitting recipe with similar word sequences and the same number of measurements. All three methods bind the supplied numbers. A valid solid can still be the wrong design.</p>
<p>Identical recipes reuse the target’s verified nominal and edited geometry. Different recipes undergo separate comparisons. Each reference passed independent construction checks and FreeCAD reopening and STEP transfer. All paths share OCCT. Physical printability was outside this test.</p>
<h2>Inspect individual requests</h2><label>Sample <select id="split"><option value="">All</option>OPTIONS</select></label><label>Constrained result <select id="status"><option value="">All</option><option>Matched</option><option>Missed</option></select></label><label>Search <input id="query" type="search" placeholder="Prompt, operation or ID"></label><output aria-live="polite"></output><section>EXAMPLES</section></main>
<script>
const el=id=>document.getElementById(id), rows=Array.from(document.querySelectorAll('details'),d=>[d,d.textContent.toLowerCase()]);
function update(){let n=0;for(const [d,text] of rows){d.hidden=['split','status'].some(k=>el(k).value&&el(k).value!==d.dataset[k])||!text.includes(el('query').value.toLowerCase());if(!d.hidden)n++}document.querySelector('output').textContent=n+' requests'}
document.addEventListener('input',update);update()
</script></html>"""
    for key, value in [
        ("FIT", str(model["rows"]["train"])),
        ("EPOCH", str(model["selected_epoch"])),
        ("CARDS", "".join(cards)),
        ("TABLE", "".join(table)),
        ("OPTIONS", options),
        ("EXAMPLES", "".join(examples)),
    ]:
        html = html.replace(key, value)
    out.write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument(
        "--runs", type=Path, help="render a fresh benchmark instead of the published snapshot"
    )
    a = p.parse_args()
    render(a.results, a.output, a.runs)
