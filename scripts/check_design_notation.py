"""Post-study paired sensitivity check. No tuning, CAD export or changes to the CLI."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch

from formacad.data import private_io
from formacad.eval import design_dialogue
from formacad.inspect import design_consensus
from formacad.models import design_text
from scripts import check_readability


def variants(sentence):
    """Test one typographical change and one lexical change, without target access."""
    pattern = r"\+/-\s*(?=\d|\.\d)"
    return (
        sentence,
        re.sub(pattern, "± ", sentence),
        re.sub(r"(?i)(?:tolerance\s+)?" + pattern, "symmetric tolerance ", sentence),
    )


@torch.inference_mode()
def measure(folder):
    models, vocab, policy = design_consensus.load(folder)
    cases = [c for c in design_dialogue.cases() if c.family == "shaft"]
    stats = {}
    for version, label in enumerate(("original", "symbol", "words")):
        tally = Counter()
        requests = []
        for c in cases:
            sentence = variants(c.text)[version]
            request = design_text.parse(sentence, limit=192, clauses=True)
            if request.numbers != design_text.parse(c.text, limit=192, clauses=True).numbers:
                raise ValueError("altered numeric input")
            requests.append(request)
            for term in request.tokens:
                tally["tokens"] += 1
                tally["unknown"] += int(term not in vocab)
        for start in range(0, len(cases), 24):
            check_readability.cool()
            chunk = requests[start : start + 24]
            outputs = []
            inputs = design_text.encode(chunk, vocab, max(len(q.tokens) for q in chunk))
            for model in models:
                output = model(inputs)
                pairs = []
                for request, ops, roles, ask in zip(
                    chunk,
                    output.operations.tolist(),
                    output.roles.softmax(-1),
                    output.ask.sigmoid().tolist(),
                    strict=True,
                ):
                    ordinary = design_text.decode(request, ops, roles, ask, extended=True)
                    # Diagnostic only. Do not send this counterfactual to the reviewer.
                    no_ask = design_text.decode(request, ops, roles, 0.0, extended=True)
                    pairs.append((ordinary, no_ask))
                outputs.append(pairs)
            for i, (query, readings) in enumerate(
                zip(chunk, zip(*outputs, strict=True), strict=True), start
            ):
                target = cases[i].target
                proposals = [p for p, _ in readings]
                for p, forced in readings:
                    if target:
                        tally["complete"] += 1
                        tally["no_ask_correct"] += int(forced.program == target)
                        tally["no_ask_wrong"] += int(
                            forced.program is not None and forced.program != target
                        )
                        tally["raw_correct"] += int(p.program == target)
                        tally["raw_wrong"] += int(p.program is not None and p.program != target)
                        tally["ask_head"] += int(p.reason == "clarify")
                    else:
                        tally["negative"] += 1
                        tally["no_ask_false_returns"] += int(forced.program is not None)
                        tally["raw_false_returns"] += int(p.program is not None)
                decision = design_consensus.decide(
                    query, proposals, vocab, votes=policy["votes"], threshold=policy["threshold"]
                )
                tally["vote_complete" if target else "vote_negative"] += 1
                tally["vote_correct_drafts"] += int(
                    target is not None and decision.program == target
                )
                tally["vote_wrong_drafts"] += int(
                    decision.program is not None and decision.program != target
                )
        stats[label] = dict(vocab=len(vocab), **tally)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    print(json.dumps(measure(parser.parse_args().models)))
