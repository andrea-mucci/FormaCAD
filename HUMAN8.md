# Collect and train on private CAD descriptions

Gen-8 can learn from independently written descriptions that the Gen-7 grammar cannot align. A reviewer marks the words supporting each field in the intended editable design. The [reader](MODEL8.md) learns the operation, field and relationship at the selected words. Unit handling and numeric copying are deterministic.

No volunteer descriptions were available for this release. The released weights use synthetic pairs. The [intake tests](tests/test_human8.py) exercise the review page, geometry checks and a local optimization step using synthetic fixtures. They provide no estimate of performance on new writers.

## Before collection

Assign anonymous writer and layout family codes and a fixed training or evaluation group. Put related variants in one family. Keep authors, families and ordered feature types separate between the two private groups. Plan the grouping before looking at predictions. Synthetic training can include the same feature orders as either group.

Ask each writer to use the [offline contribution form](scripts/human7.html) and their own words before seeing model phrasing. The supported task is a centered rectangular plate with two or three holes, rectangular through windows, round bosses or round pockets. Ask for dimensions, units, center positions and which values should stay linked during edits. Avoid identifying, confidential and third-party material.

Prepare the intended request object with canonical Gen-7 parameter names, ordered features, optional relations and empty `edits`. Review the solid and perturb linked dimensions. Have the writer verify the pairing, authorship, rights and assigned use. Keep the downloaded original and preserve its wording and split. Never move an evaluation submission into training.

## Review the training group

Open the [offline annotation page](scripts/annotate8.html) and load one consented training file. Expand the intended design. Select the relevant text, choose a field and press **Mark selection**. Repeat a selection to replace it.

* Mark a single operation word for the plate and each feature. Each operation and its fields must form a contiguous group. A size can appear before its noun.
* Mark each signed decimal number, including its sign, and the unit token that applies to it. For a shared unit, mark specific suffixes first and fill the remaining units together. The importer checks the same unit positions the reader uses. A trailing unit applies to a dimension triple. Unmarked values otherwise inherit the first unit only when the unit is unambiguous throughout.
* For a live link, start the phrase on the decisive word. For example, select “linked to feature 1” for the second feature's Y coordinate. Include any explicit source number. Verify the source field and sign against the graph. Each link needs its own starting word.

Confirm review and save the annotation. The file wraps the original submission with schema `formacad.private.spans.v1`, a review flag and a `spans` object. Ranges are zero-based Unicode code point offsets with an exclusive end. Operations use keys `plate`, `f1`, `f2` and optionally `f3`. A parameter carries `value` and `unit` ranges. A related field carries one `link` range. Only the first token in that phrase receives the relationship label. The reviewed graph supplies its sign and source.

Keep **evaluation files in the original contributor format**. The scorer never needs their annotations. Requests outside the reader's vocabulary or length limit remain in the denominator when the reviewed graph and submission are valid.

## Validate, then fit locally

Keep separate private folders under ignored `runs/`. Protect the original downloads too. Do not publish private files, proposals, logs or weights. Even a checkpoint vocabulary can reveal submitted words.

```sh
py=.venv/bin/python
"$py" -m cadbench.human8_intake \
  --train runs/private8/annotated/*.jsonl --test runs/private8/test/*.jsonl
"$py" -m cadbench.human8_intake \
  --train runs/private8/annotated/*.jsonl --test runs/private8/test/*.jsonl \
  --reviewed --output runs/private8/fit
"$py" -m cadbench.cad_request propose "$prompt" --mode gen8-whole \
  --language-weights runs/private8/fit/model8.pt --output runs/private8/proposal
```

Replace `$prompt` with a new request. Choose fresh output directories. The importer checks declarations, split isolation, canonical graph structure, nominal OCCT solids, training span alignment, converted dimensions and explicit source indices. It rejects repeated normalized wording and exact public graphs from the Gen-7 and Gen-8 multi-feature training and wording suites. It also checks evaluation inputs against the corresponding training inputs after tokenization under both fitted vocabularies. These checks cannot verify identity, rights, semantic intent, near paraphrases or all earlier benchmark overlap. Compare annotations with originals and review those issues independently. Record exclusions and their reasons, especially descriptions that cannot be represented. Keep the untouched evaluation set fixed through the comparison.

The private fit starts from scratch with the synthetic corpus plus each reviewed training record once per epoch. Evaluation records stay out of vocabulary construction and optimization. The private `aggregate.json` compares the released and refitted standalone readers on the same evaluation requests. It counts exact editable graphs, wrong returns and refusals after nominal geometry checks. This score omits fallback routes, edit stress tests and manufacturing checks. Report writer and family counts, exclusions and uncertainty alongside outcomes. Share only anonymous aggregate counts when safe and permitted.
