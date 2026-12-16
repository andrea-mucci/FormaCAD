"""Write a local, offline evidence sheet for Gen-71/72 shafts and Gen-73/74 dimension decisions."""

import argparse
from html import escape
import os
from pathlib import Path

import torch

from formacad.cli.design import clarification
from formacad.data import private_io
from formacad.inspect import design_consensus, design_measurements, design_scope
from formacad.models import design_text as text

LABELS = {
    "diameter": "Shaft diameter",
    "length": "Shaft length",
    "wall": "Bushing wall",
    "height": "Insertion per bushing",
    "flange": "Flange thickness",
    "clearance": "Diametral clearance",
    "tolerance": "Tolerance per diameter",
    "span": "Housing length",
    "shell": "Housing wall",
}
HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>FormaCAD · Shaft review</title>
<style>
body{max-width:62rem;margin:3rem auto;padding:0 1.4rem;font:1rem/1.55 system-ui;color:#162e39}
h1{font-size:clamp(1.8rem,5vw,2.7rem);line-height:1.15;margin:1rem 0}
small{font-weight:bold;letter-spacing:.1em;color:#126557}
article,pre{background:#f2f6f7;padding:1rem;white-space:pre-wrap;overflow-wrap:anywhere}
details{border-bottom:1px solid #c5d5d9;padding:1rem 0}
summary{cursor:pointer}summary b{display:inline-block;min-width:14rem}
span{float:right;color:#126557;font-weight:600}.check{color:#953600}
mark{background:#ffdf91;padding:.1rem}footer{margin-top:2rem;color:#486270}
@media(max-width:40rem){span{display:block;float:none}}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;text-align:left}
th,td{border-bottom:1px solid #dfe7ea;vertical-align:top;padding:.65rem .5rem}
th{font-size:.875rem;background:#eff5f5}td:first-child{font-variant-numeric:tabular-nums}
td small{display:block;color:#546472;font-weight:400;letter-spacing:0}
</style>
<small>FORMACAD &nbsp; / &nbsp; GEN-71 &nbsp; / &nbsp; PRIVATE REVIEW</small>
"""


def field_status(key, request, evidence):
    """Report agreement separately from correctness. Do not repair a value."""
    intervals = [spans.get(key) for spans, _ in evidence]
    if len(intervals) != 3 or None in intervals or len(set(intervals)) != 1:
        return "Check phrase boundaries"
    a, b = intervals[0]
    source = [p for p in request.positions if a <= p <= b]
    if len(source) != 1 or any(
        [p for p in roles if roles[p] == key] != source for _, roles in evidence
    ):
        return "Check number assignment"
    return "Three matching predictions"


def measurements(request, drafts):
    """Keep ambiguous numbers and model refusals visible, even without a CAD draft."""
    rows = [design_measurements.trace(request, draft) for draft in drafts]
    if len(rows) != 3 or any(len(row) != len(request.numbers) for row in rows):
        raise ValueError("incomplete source evidence")
    yield "<h2>Which numbers did each model use?</h2>"
    yield (
        "<p>The field below each status is the model’s assignment after the component check. "
        "Unresolved means the model withheld the draft or the reviewer could not verify the change. "
        "A later check can still veto a draft. Read the original request before accepting a value.</p>"
        '<div class="scroll"><table><thead><tr><th>Quantity</th><th>Source label</th>'
        "<th>Model 1</th><th>Model 2</th><th>Model 3</th></tr></thead><tbody>"
    )
    for trio in zip(*rows, strict=True):
        first = trio[0]
        literal = " ".join(filter(None, (first["number"], first["unit"])))
        yield (
            f"<tr><td>{escape(literal)}<small>Token {first['token'] + 1}</small></td>"
            f"<td>{escape(first['label'] or '—')}</td>"
        )
        for item in trio:
            role = item["role"] or "No draft"
            yield f"<td>{escape(item['status'].capitalize())}<small>{escape(role)}</small></td>"
        yield "</tr>"
    yield "</tbody></table></div>"


def render(
    sentence, request, vocab, decision, evidence, *, amendments=False, drafts=None, subwords=False
):
    unknown = sum(t not in vocab for t in request.tokens)
    parts = [HEADER.replace("GEN-71", "GEN-72") if amendments else HEADER]
    if drafts is not None:
        parts = [
            HEADER.replace("GEN-71", "GEN-74" if subwords else "GEN-73").replace(
                "Shaft review", "Dimension review"
            )
        ]
    if decision.program is None:
        parts += [
            "<h1>Clarification needed</h1>",
            "<article>"
            + escape(
                clarification(
                    decision.reason,
                    unknown,
                    shaft="shaft" in request.tokens
                    and bool(set(request.tokens) & {"bush", "bushes", "bushing", "bushings"}),
                )
            )
            + "</article>",
        ]
    elif decision.program.ops[0] != "shaft":
        if drafts is None:
            raise ValueError("this evidence sheet covers shaft drafts only")
        parts += [
            "<h1>Review the proposed dimensions</h1>",
            "<article>" + escape(" · ".join(decision.program.ops)) + "</article>",
            "<p>Source values in mm, degrees or counts. Check converted fits and signs.</p><ul>",
            *(
                f"<li>{escape(name)} &nbsp; {value}</li>"
                for name, value in decision.program.values.items()
            ),
            "</ul>",
        ]
    else:
        parts += [
            "<h1>Check the shaft assembly</h1>",
            "<p>Open each field to inspect the three predicted phrases. Agreement means that all three models selected the same phrase and their raw role scores identified its number. Matching predictions can all be wrong. The phrase predictions are separate from the graph decision. Check the original request, units, fits and drawing before use.</p>",
            "<p>Draft dimensions in mm. A per-side clearance doubles when expressed across a diameter. The excerpts use normalized tokens.</p>",
        ]
        words = list(request.tokens)
        for pos, literal in zip(request.positions, request.numbers, strict=True):
            words[pos] = literal
        for key, label in LABELS.items():
            status = field_status(key, request, evidence)
            style = "check" if status.startswith("Check") else ""
            value = decision.program.values[key]
            parts.append(
                f'<details><summary><b>{label}</b> {value} mm <span class="{style}">{status}</span></summary>'
            )
            for i, (spans, _) in enumerate(evidence, 1):
                excerpt = "No single labelled quantity"
                if key in spans:
                    start, end = spans[key]
                    excerpt = " ".join(
                        f"<mark>{escape(words[j])}</mark>"
                        if j in request.positions
                        else escape(words[j])
                        for j in range(start, end + 1)
                    )
                parts.append(f"<p>Model {i} &nbsp; {excerpt}</p>")
            parts.append("</details>")
    if drafts is not None:
        parts.extend(measurements(request, drafts))
    if subwords:
        codec = text.Pieces(vocab, text.LENGTH_UNITS | text.ANGLE)
        metric = codec.coverage([request])
        parts.append(
            f"<h2>Spelling coverage</h2><p>{metric['inventory']} subword entries · "
            f"{metric['unknown']}/{metric['pieces']} unknown pieces "
            f"({metric['unknown'] / metric['pieces']:.2%}). "
            "A word can have a complete spelling while its meaning remains uncertain. "
            "The review checks the original words.</p>"
        )
    parts += [
        "<h2>Original request</h2>",
        f"<pre>{escape(sentence)}</pre>",
        f"<footer>Vocabulary {len(vocab)} · Unknown tokens {unknown}/{len(request.tokens)} ({unknown / len(request.tokens):.2%}) · Keep this file local</footer></html>",
    ]
    return "\n".join(parts)


@torch.inference_mode()
def inspect(sentence, folder):
    request = text.parse(sentence, bindings=True, limit=text.INFERENCE_LIMIT)
    locked = private_io.read_unique(folder / "review.json")
    amendments = set(locked["checkpoints"]) == set(map(str, design_consensus.AMENDMENT_SEEDS))
    receipt = folder / "release.json"
    retention = receipt.is_file() and private_io.read_unique(receipt).get("retention", False)
    subwords = receipt.is_file() and private_io.read_unique(receipt).get("subwords", False)
    models, vocab, policy = design_consensus.load(
        folder,
        grounding=not (amendments or retention or subwords),
        amendments=amendments,
        retention=retention,
        subwords=subwords,
    )
    evidence, drafts = [], []
    for model in models:
        output = text.forward_batch(model, [request], vocab, len(request.tokens))
        drafts.extend(text.predictions(model, [request], output))
        names = output.roles[0].argmax(-1).tolist()
        roles = {p: text.ASSEMBLY_ROLES[names[p]] for p in request.positions}
        evidence.append((text.support_spans(request, output.endpoints[0]), roles))
    reviewer = design_measurements if retention or subwords else design_scope
    decision = reviewer.decide(
        request, drafts, vocab, votes=policy["votes"], threshold=policy["threshold"]
    )
    return render(
        sentence,
        request,
        vocab,
        decision,
        evidence,
        amendments=amendments,
        drafts=drafts if retention or subwords else None,
        subwords=subwords,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path, help="Fresh private output directory")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.request.stat().st_size > 8192:
        parser.error("expected a short request")
    page = inspect(args.request.read_text(encoding="utf-8"), args.models)
    private_io.private_output(args.output)
    (args.output / "review.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
