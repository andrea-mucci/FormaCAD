"""Post-hoc wording substitutions on the refused prose suite, without changing weights."""

import json
from collections import Counter
from itertools import product
import torch

from . import model14, scaling12, scaling14


def run():
    torch.set_num_threads(1)
    rows = []
    for r in json.loads(scaling14.INPUT.read_text()):
        if r["suite"] != "prose":
            continue
        scores = {}
        for omit, verb in product((False, True), repeat=2):
            text = r["text"]
            if omit:
                text = text.replace("First I'd like", "I'd like", 1)
            if verb:
                text = text.replace("following feature", "matching feature")
            score = scaling12.evaluate(
                dict(text=text, request=r["request"]), model14, model14.WEIGHTS, True
            )
            scores[
                ("omit_first" if omit else "keep_first") + ("_matching" if verb else "_following")
            ] = score
        rows.append(dict(pair=r["pair"], scores=scores))
    return dict(
        scope="Exploratory substitutions after inspecting failures. Same targets and weights. These are not new held-out results.",
        inputs_sha256=scaling12.digest(scaling14.INPUT),
        weights_sha256=scaling12.digest(model14.WEIGHTS),
        totals={k: dict(Counter(r["scores"][k] for r in rows)) for k in rows[0]["scores"]},
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
