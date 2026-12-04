# Whole-design attachment data

The [generator](cadbench/context_data.py) asks a model to attach a cut to one of several earlier round bosses. For example, “on the tallest boss” requires comparing earlier heights, even when a through-hole intervenes. The selected boss becomes a permanent parent in the editable design. Shortening it later keeps its cut attached.

## Design splits

| Split | Designs | Child attachments | Nominal and edited states |
| --- | ---: | ---: | ---: |
| Training | 3,500 | 5,038 | 20,856 |
| Validation | 200 | 285 | 1,173 |
| Held-out wording | 32 | 48 | 202 |
| Held-out candidate count | 32 | 48 | 198 |
| Held-out total | 64 | 96 | 400 |

Each prompt describes a rectangular plate, two to four plain round bosses, an optional separate hole and one or two boss-local cuts. Measurements mix millimetres and centimetres. Boss centres use the plate centre as origin. The benchmark has no mirrored bosses, tied ranks or implicit references. A through cut penetrates both the boss and plate. A pocket starts on its parent's top face. If two children select the same parent, they use opposite local X offsets.

Each target has one explicit parent index per cut. Feature indices include intervening operations and exclude stock. The generator chooses from eight adjectives.

| Words | Comparison at the original dimensions |
| --- | --- |
| leftmost, rightmost | Minimum or maximum centre X |
| shortest, tallest | Minimum or maximum boss height |
| narrowest, widest | Minimum or maximum boss diameter |
| earliest, latest | First or last eligible boss in feature order |

The saved labels include the measurement roles and the parameter name bound to each mention. These let the evaluator apply the same edits to a predicted design even if its parameter names differ. Only the prompt is model input at evaluation time.

## Paired tests

Each held-out pair repeats every child instruction verbatim. For a dimensional reference, the second design exchanges the two extreme values in the relevant dimension. For an order reference, it exchanges a boss and a separate hole at opposite ends of the preceding operations. This moves the selected boss to a different feature index. Passing both designs therefore requires distinguishing the earlier context. A model that always chooses the same index from the child wording cannot pass a pair.

* The wording subset uses two or three bosses with reserved attachment phrases. The adjectives themselves occur in training.
* The candidate-count subset uses four bosses and familiar attachment wording. Half the designs have seven features, beyond the six-feature maximum in this new training generator.
* Every adjective is tested in two pairs per subset as the first child's reference. Some designs also have a second child. Its parent can change independently.

Replacing each measurement and its unit with a placeholder gives 3,500 distinct training prompts, 200 validation prompts and 40 held-out prompts. None crosses split boundaries. Shorter phrases and design structures recur.

The rows in a pair are dependent. Report complete pairs alongside per-design accuracy. All prompts are synthetic and share a constrained vocabulary. These tests measure contextual selection within that vocabulary.

## Edit and geometry audit

Each distinct parent receives independent horizontal position and height edits. Each child receives a local Y edit. Numeric references also trigger an edit exchanging the selected extreme value with another boss's value. This deliberately changes which boss would win if the adjective were evaluated again. The original parent index remains fixed.

To regenerate the three JSONL files and the [audit summary](results/context/data-check.json), run from the project root in the configured environment.

```sh
.venv/bin/python -m cadbench.context_data --jobs 2 \
  --output runs/context-audit.json --export runs/context-rows
.venv/bin/python -m unittest tests.test_context_data
```

The audit checks clause counts, parsed measurements and bound values. It compiles every graph, including edit guards. For all held-out designs and the first eight designs of each other split, it compares the generated solid at every state with a separate CadQuery construction. Both routes use OCCT. The summary includes SHA-256 hashes of the exact exported JSONL files. The row order and seeds are fixed by split.
