"""Can a training-derived phrase dictionary recover the same assignments?"""

from collections import defaultdict
import json
from . import advanced14 as a, advanced14_train, advanced14_eval, advanced14_words as words


def signature(tokens):
    if tokens[0] in words.VERBS:
        tokens = tokens[1:]
    return words.signature(tokens)


def run():
    table = defaultdict(set)
    for line, labels in advanced14_train.training():
        for (tokens, _), label in zip(a.phrases(line), labels, strict=True):
            table[signature(tokens)].add(label)
    counts = {}
    for row in advanced14_eval.cases():
        if row["suite"] not in ("ordered", "reordered"):
            continue
        group = counts.setdefault(row["suite"], dict(n=0, exact=0))
        group["n"] += 1
        recovered = []
        for line in a.draft13.clauses(row["text"])[1:]:
            labels = []
            for tokens, _ in a.phrases(line):
                candidates = table[signature(tokens)]
                labels.append(next(iter(candidates)) if len(candidates) == 1 else None)
            recovered.append(labels)
        group["exact"] += int(recovered == row["labels"])
    return dict(
        scope="Exact operation and field assignments on the two supported phrase suites. No neural predictions, geometry scoring or prompt controls.",
        signatures=len(table),
        conflicts=sum(len(v) > 1 for v in table.values()),
        totals=counts,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
