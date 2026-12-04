# Review a proposed CAD recipe

The editor runs in a local browser tab, including when disconnected. It is for the plate and disk [recipe language](HYBRID_GEOMETRY.md). The separate placement and machining tools have different schemas.

## Correct a proposal

Use **Open another proposal** in the supplied HTML file to load local JSON. Alternatively, generate a page with one proposal embedded. From the project directory, using a fresh filename, run

```sh
.venv/bin/python -m cadbench.binding predict \
  'Use a rectangular plate with depth 100 mm, width 72 mm and thickness 12 mm. Drill a centered through hole with diameter 6.5 mm.' \
  --output proposal.json
.venv/bin/python scripts/review-editor.py proposal.json review.html
```

Open review.html locally. Saved hybrid recipes and language proposals with a valid token structure also work. If parsing failed entirely, restate the request first.

1. Compare the original request with the top and front projections. For clause predictions, inspect the original feature assignments, unfamiliar words and any disagreement with the previous model. These original notes stay fixed while you edit.
2. Correct each feature type and its dimension assignments. Select the same numbered dimension wherever sizes must stay linked. To split a link, add an independent dimension, enter its value and select it on the relevant feature. Equal values in different entries remain independent.
3. Remove unused dimensions. This renumbers later entries. Sizes use millimetres and positions follow fixed quarter spans. The live drawing is schematic. Hidden features can overlap in projection. The editor checks basic clearances and pocket depth. It cannot establish intent, CAD validity or printability.
4. Confirm the interpretation and download reviewed.json. Changes clear the confirmation. Closing or reloading discards unsaved edits. The downloaded file includes the request, the original assignment and the corrected recipe. Keep sensitive prompts private.
5. Put reviewed.json in the project directory. Build and check the editable part with a fresh output directory. Add edit commands only after checking the final dimension numbers. For example, if the width is now @1, the second command tests a change to that width.

```sh
.venv/bin/python -m cadbench.hybrid --recipe reviewed.json --output runs/reviewed
.venv/bin/python -m cadbench.hybrid --recipe reviewed.json --edit 'Set @1 to 80 mm' --output runs/wider
```

The explicit recipe path uses your corrected assignments directly. The exporter compares the solid with an independent construction, reopens FreeCAD and checks STEP transfer. It does not repeat automatic language acceptance. Examine the saved part and any linked edits before use.

## Collect separate human descriptions

Generate the offline participant page from the frozen study definitions with

```sh
.venv/bin/python scripts/review-editor.py --study results/binding/study.jsonl human-study.html
```

Give participants only that page. It displays drawings, feature requirements and linked measurements. It omits reference programs, model predictions and example prompts. The visible specification is necessarily sufficient to reconstruct each target.

Participants should describe each chosen part independently in their own English words, without AI. Each independent measurement appears once with units. State links and feature counts in words. The form permits skipped designs, checks the measurements, requires a pseudonymous author code and asks for explicit authorship and local evaluation consent. These are self-attestations. The page stores drafts in memory and offers a local JSONL download. Nothing is submitted automatically.

Use a different code for each person. Keep responses and per-author outputs private. Evaluate only voluntarily shared files, report aggregate results and exclude responses from training. With a fresh output directory, run

```sh
.venv/bin/python -m cadbench.author_study descriptions-writerA.jsonl --output runs/author-evaluation
```

The form checks numbers, not whether the wording actually describes the target. Review ambiguous responses and report exclusions, missing answers and author counts. The form itself supplies no human evaluation evidence.

## Test the tools

Run `.venv/bin/python -m unittest tests.test_review_editor -v`. Node enables the headless JavaScript tests. They exercise corrections, review state, invalid assignments, exact units and consent using a small simulated document. Browser layout and native file pickers need separate interactive testing.
