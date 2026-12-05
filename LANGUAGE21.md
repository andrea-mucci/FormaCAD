# Local language routing for editable opening changes

This component reads an English instruction and an existing single-opening or solid section recipe. It proposes one of three final forms, or asks for clarification. The supported forms are a solid, a cavity with a floor and a through opening. The proposal preserves the exterior. It creates a new recipe and STEP, with an optional editable FreeCAD document. Verify the proposed operation, dimensions and wall clearance before use.

## Start with synthetic phrases

Use the project environment and fresh output directories. Supply a trusted recipe from the [section fitter](ORGANIC20.md) or [generator](GENERATE20.md). The optional native check uses the [FreeCAD environment](FREECAD.md).

```sh
umask 077
python -m cadbench.language21_train --output runs/router
printf '%s\n' 'create a pocket' > runs/instruction.txt
python -m cadbench.language21 runs/solid/recipe.json --weights runs/router/model.pt \
  --instruction runs/instruction.txt --output runs/question
```

Read decision.json. When a new opening needs a size, rerun with an explicit radial fraction and another output path. For example, the following request uses 60% of the exterior radius from the section center. This is a shape scale. Wall thickness can vary.

```sh
python -m cadbench.language21 runs/solid/recipe.json --weights runs/router/model.pt \
  --instruction runs/instruction.txt --opening-scale 0.60 --native --output runs/proposal
```

A new floor uses the interior elevation nearest 12% of height. With only two exterior sections, the editor inserts one there. Check floor_mm. Existing openings retain measured contours where available. For a proportional radial cavity, cutting through extends the measured ratio to the base. Other openings use the contour extension in the [mesh editor](GEN20.md). Check any extrapolated wall. Multiple openings require manual selection. The router does not support that selection or arbitrary dimensional instructions.

## Review and train privately

Generate [writing cards](GEN20.md) and keep separate writers for training and evaluation. Run the card collector across submissions to check aliases and split boundaries. Review authorship, consent, meaning and geometry for each answer. Only accept an instruction that describes the intended change. Leave held, superseded or disputed answers out. Keep source files, reviewed rows, weights and evaluations in ignored local directories.

For a complete corrected training submission, record only the individually accepted one-based card numbers. Replace the example numbers with your actual decisions. This command records the reviewer's assertion. It cannot establish human authorship or agreement by itself.

```sh
python -m cadbench.language21_review runs/answers.json --accept-reviewed 1 2 \
  --output runs/reviewed.jsonl
python -m cadbench.language21_train --reviewed runs/reviewed.jsonl --output runs/personal
python -m cadbench.language21_eval --reviewed runs/reviewed.jsonl \
  --model runs/personal --native
python -m unittest tests.test_language21
```

For multiple writers, concatenate their reviewed JSONL files once, excluding replaced responses. The trainer requires corrected training pair IDs and matching recipes, targets, source operations, local consent, human attribution and positive review flags. It rejects repeated writer and design combinations. Keep an independent writer test outside this workflow. Retrain after removing revoked contributions.

## What the model learns

A 98,692-parameter feed-forward classifier starts from random weights. It hashes word unigrams, adjacent pairs and character fragments of length three to five into 2,048 values. It also sees the source opening class. Training uses 324 project-generated examples including ambiguous requests. Each reviewed instruction gets six copies for weighting. Copies do not count as additional writers or independent examples. Geometry execution is deterministic and independent of the point and depth transformer.

The router checks negation, conflicting operation cues, unsupported sizing, low scores and attempts to repeat the current opening type. It can miss ambiguity or ask unnecessarily. Scores and thresholds are uncalibrated. A request for clarification saves the input and decision only. Proposals remain subject to review. No source geometry is overwritten.

## Reading the benchmark

The report separates synthetic-only predictions, folds that omit the evaluated design and repeated normalized wording, and predictions on the complete fitting set. The same writer can appear in multiple folds. Template and guard development can reflect familiar wording. These comparisons cannot demonstrate independent language generalization.

Raw accuracy counts the highest scoring label. Routed accuracy requires accepting the operation, even if its scale needs clarification. Proposal counts require enough information to build. Synthetic paraphrases reuse wording across starting shapes. Their ambiguity checks are separate. Only the complete fitting model executes CAD during this benchmark. When the operation is known but scale is missing, the benchmark supplies the reference scale in a separately marked assisted trial. This is an upper bound on performance after clarification.

Each executed STEP is reopened and compared with the reference via both Boolean differences, normalized by reference volume. A match requires the correct operation and relative difference below one part per million. Native checks also reopen and recompute at nominal and 5% greater height. They do not establish print suitability. Require independent writers and a reduction in incorrect proposals before replacing the synthetic baseline in a wider workflow.
