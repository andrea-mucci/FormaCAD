# Gen-22 shared geometry and edit transformer

One 100,380-parameter checkpoint reconstructs an upright section loft from oriented samples, registered depth maps or both. Given a short English instruction, the same checkpoint predicts how the observed opening should change. It supports solids, cavities and passages. It can reconstruct two openings, but requests manual selection when asked to edit them.

## Use a checkpoint

Use the project CAD environment. Keep observations, text, weights and derived files in private storage. Supply an NPZ in the [Gen-21 convention](GEOMETRY21.md). Each output directory must be new.

```sh
umask 077
python -m cadbench.unified22 runs/input.npz --weights runs/unified/model.pt \
  --output runs/base
python -m cadbench.unified22 runs/input.npz --weights runs/unified/model.pt \
  --recipe runs/base/recipe.json --instruction runs/edit.txt --output runs/change
```

Omit `--recipe` to reconstruct and edit in one command. To edit a recovered loft, supply that recipe and matching observations. The guard checks the opening class. You must check that dimensions, registration and identity agree. For a later change, refresh the observations to match the edited source. There is no persistent conversation state.

Inspect decision.json. A question leaves the input intact and exports no edited solid. When asked for a new opening size, repeat with `--opening-scale 0.6` or another radial fraction strictly between zero and one. A radial scale need not yield constant wall thickness. The [Gen-21 edit rules](LANGUAGE21.md) determine floor placement and how existing contours extend. Check wall clearance and local detail. Add `--native` to verify the FreeCAD result at two heights. Use `--modalities points` or `--modalities views` for a single observation type. The `--network-only` flag disables contour refinement.

## Require agreement before proposing an edit

Add two independently trained checkpoints to an edit command. The primary model still reconstructs the source. Every model sees the same registered observations, instruction and current recipe for the editing decision.

```sh
python -m cadbench.unified22 runs/input.npz --weights runs/unified/model.pt \
  --agree runs/unified/seed-2202.pt runs/unified/seed-2203.pt \
  --recipe runs/base/recipe.json --instruction runs/edit.txt --output runs/review
```

Only identical guarded proposals proceed. If all models ask the same question, the editor retains that question. A disagreement produces a new question and no edited solid. The top-level decision controls export. Inspect votes for individual predictions. The top-level neural scores describe the primary checkpoint. Shared training examples can cause correlated mistakes even when all models agree.

## What the network learns

1. Five height bands per modality become ten geometric tokens. The first pass through two shared attention layers estimates the original topology, dimensions and radial sections. Missing modalities are masked. The original prediction is independent of the requested edit.
2. Each word becomes a normalized vector of hashed character trigrams and four-grams, projected to the same 64 channels. The second pass through those **same layers** attends to both geometric and ordered word tokens. One head identifies the request and another predicts a target opening state or asks for clarification. Training includes instructions whose correct action depends on whether a floor is present.
3. A deterministic check requires agreement between the inferred source, current recipe, requested operation and target prediction. It also checks confidence, conflicting requests and missing dimensions. Thresholds are heuristic. A proposal still needs human review.
4. The existing geometry decoder, contour fitting and CAD kernel construct and validate the result. The model predicts a bounded set of operations and parameters. It cannot generate arbitrary CAD code, infer every dimension or recover original feature history.

## Reproduce training and evaluation

```sh
python -m cadbench.unified22_train --output runs/unified
python -m cadbench.unified22_eval --weights runs/unified/*.pt --output runs/decisions
python -m cadbench.unified22_replay --weights runs/unified/model.pt \
  --output runs/edits --native
python -m unittest tests.test_unified22
```

Training starts from random weights for seeds 2201, 2202 and 2203. The first seed is the predetermined primary checkpoint. Each fit uses 600 AdamW updates with learning rate 0.001, batch size 32 and gradient norm limit 1. The 540 synthetic sources each supply three observation combinations. Each batch pairs geometry with independently sampled project-written instructions from 54 phrases and three prefixes. The label depends on the source shape. No human responses or external meshes enter this base fit.

The objective adds topology cross entropy, masked size error weighted by 3, radial absolute error weighted by 9, conditional action cross entropy weighted by 0.45 and request classification cross entropy weighted by 0.25. Within action loss, clarification has weight 0.35 to reduce the influence of frequent abstentions.

The decision benchmark crosses 20 withheld paraphrases with 60 held-out synthetic shapes. These 1,200 combinations reuse prompts and shapes. They are correlated and cover a narrow vocabulary. The raw action score includes cases where asking is correct. Report actionable cases and incorrect proposals separately. The guarded decision test supplies the true before recipe for checks. The neural predictions use observations and text alone. The missing-input controls suppress a stream at inference and score raw predictions only. They are diagnostic and outside normal use.

Optionally pass `--review` with an approved local training review JSONL to run a separate private diagnostic. Never publish its results or claim independent writer generalization. Do not publish an evaluation directory that contains private.json.

The replay command tests actual edit execution from samples and text on three held-out shapes, including the same instruction applied to different opening states. One request supplies a radial scale. It applies the same edit semantics to the true source to define a reference, then compares reopened STEP against that reference at resolution 96. A question or failed reconstruction counts as zero material overlap. The first case also receives native checks when requested.

## Measured synthetic results

Of the 1,200 trials, 384 call for a change and 816 should prompt a question. Always asking therefore scores 68% on raw action accuracy. The first two score columns below measure neural predictions before guards. The proposal counts show what a reviewer would receive after guards, including mistakes on cases that should have prompted a question.

| Seed | Correct actions / 1,200 | Correct changes / 384 | Correct proposals | Wrong proposals | Questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2201 | 1,018 | 306 | 215 | 65 | 920 |
| 2202 | 1,056 | 363 | 256 | 2 | 942 |
| 2203 | 1,080 | 325 | 254 | 34 | 912 |

Requiring all three models to agree reduced wrong proposals from 65 to zero on these same 1,200 trials. Correct proposals fell from 215 to 186, covering 48.4% of the 384 requested changes. The system asked 1,014 questions, including 46 appropriate opening-size requests. Models disagreed on 231 trials. This rule was introduced after reviewing the single-model results. Treat these numbers as development diagnostics and test the rule on fresh writers and designs.

The primary checkpoint recognized the correct switch of floor state on 91 of 96 applicable trials. Removing geometry reduced this to 36. Removing text reduced it to 48. Across all decisions, points plus text scored 1,024 and views plus text scored 1,026. Combining both geometry streams with text scored 1,018. The experiment supports conditioning on geometry and language. It does not establish an advantage from adding the second geometry stream.

The six fixed end-to-end requests all produced the expected opening type and reopened STEP. Mean material overlap reached 94.23%. The first result also reopened in FreeCAD at two heights. These examples reuse three source shapes and cover a small subset of the wider decision benchmark.

**Keep review mandatory.** Errors vary substantially across seeds and 65 of 280 primary proposals were wrong. Collect separate validation prompts from independent writers before choosing a deployment checkpoint or changing thresholds. See the [synthetic aggregate](results/gen22/language.json) for ablations and clarification counts.
