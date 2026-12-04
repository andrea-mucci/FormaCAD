# Predicting inclined holes and dependent cuts

The shared neural parser now predicts 12 operation labels. A single description can combine inclined holes, reflected placements, edge anchors, slots, pockets, ordinary bosses, bored bosses and recessed holes. The compiler translates the prediction into editable expressions. The network sees the words and measurement positions. The decoder copies the supplied numbers, converts units and connects explicitly shared fields.

Try the [interactive review](results/general/example/review.html), [native FreeCAD example](results/general/demo/part.FCStd), [CadQuery source](results/general/demo/part.py) or [STEP solid](results/general/demo/part.step). The example combines two reflected inclined holes with a through-bored boss and a blind-bored boss. Both bosses share an inner diameter. I used explicit wording for that link after an earlier, shorter description led the first checkpoint to link the outside diameters.

## What changed under edits

The example passed separate checks for the nominal design and five independent edits. The [export record](results/general/demo/result.json) contains per-state shape comparisons. The [direct OCCT audit](results/general/audit.json) read all six STEP files.

| Parameter | Edit | Expected effect |
| --- | --- | --- |
| `f1_angle` | 20° to −25° | Reverse the lean while preserving reflection |
| `thickness` | 14 to 19 mm | Move the inclined exits while keeping the entry coordinates |
| `f2_bore` | 8 to 10 mm | Enlarge both linked openings |
| `f3_height` | 12 to 7 mm | Move the blind floor into the plate while preserving its 9 mm depth |
| `width` | 180 to 200 mm | Keep the right boss 30 mm from its edge |

The [geometry guide](ADVANCED_GEOMETRY.md) defines the right-hand rotation convention, degree parameters and conservative clearance bounds. An inclined hole enters the top face and rotates about global X or Y by up to 45° in either direction. Reflection transforms the direction and the position. The two boss operations express a fixed parent and child relationship. Arbitrary support faces, compound rotations, unconstrained intersections and general feature dependency graphs remain future work. These checks establish CAD geometry only. They do not establish printability.

## Benchmark

| Prompt set | Previous shared | First expanded | Final expanded |
| --- | ---: | ---: | ---: |
| Historical absolute placement | 141/144 | 143/144 | 143/144 |
| Historical relative placement | 73/88 | 84/88 | 85/88 |
| Historical recessed holes | 90/96 | 66/96 | 96/96 |
| **Historical total** | **304/328** | **293/328** | **324/328** |
| Unseen combinations of earlier operations | 60/60 | 60/60 | 60/60 |
| Earlier reserved wording | 47/60 | 53/60 | 60/60 |
| Earlier AI-authored descriptions | 11/16 | 12/16 | 15/16 |
| Advanced synthetic wording | 0/48 | 12/48 | 48/48 |
| Advanced AI-authored descriptions | 0/16 | 13/16 | 15/16 |
| Final contrast prompts | 0/20 | Unmeasured | 17/20 |

The previous checkpoint had no inclined-hole or dependent-boss outputs. Its zeros on the new tasks measure the capability gap. On the original 464 prompts the score rose from 422 to 459. The revised model gained 21 historical cases and lost one. The final result was **539/548** across all sets, with three refusals and six incorrect proposals. This pooled figure depends on the chosen mix of tasks.

**The strongest generalization check was 8/10 complete contrast pairs.** All three missed prompts selected too many mirror copies. Two had no clarification question. All four pairs with identical nominal shapes and different edit behaviour passed. No model changes were made in response to the contrast outcomes.

**What contributed to the score?** The first expanded run often missed reflection instructions. The final decoder standardizes equivalent centre-line spellings and reflection phrases before neural inference. This change was informed by the advanced wording benchmark. Disabling it reduced that set from 48 to 46 successes and left the other five mixed scores unchanged. Geometry checks recovered six additional designs across the 220 mixed prompts. The final 215 successful mixed predictions also matched the exact parameter graph and bindings. The model asked clarification questions on 52 of 545 returned proposals. Three incorrect proposals had no question. The review step remains important.

Each success requires a nominal match and all specified edits. A rejection counts as a miss. The 328 historical prompts use their original target constructors. The previous model was run again and its predictions and edit bindings were checked against the archived records before reusing those scores. The new model's geometry was evaluated again. On mixed cases, an exact graph and binding match reuses the verified reference graph build. Other predictions are built separately and edited by corresponding measurement occurrence. The workplane reference, graph, FreeCAD and direct STEP checks share the OCCT kernel family.

Read the [mixed summary](results/general/summary.json), [individual predictions](results/general/scores.jsonl), [historical comparisons](results/general/paired.json) and [specialist comparison](results/general/transfer.json). The historical and earlier mixed sets informed development. The 20 contrast prompts were written separately by an AI assistant without viewing model outputs. Four pairs have equal starting geometry and diverge only after editing. The [overlap audit](results/general/overlap.json) found no complete contrast clauses repeated from training before inference-time spelling normalization. Related phrases and simple layouts can recur. Human performance remains unmeasured.

## How the model works

* **Training.** A randomly initialized convolutional encoder shares three residual layers across operations. It predicts a role for each measurement and uses pooled features to predict operation, X and Y origins and reflection. The final model has 48,947 parameters. It is an intermediate semantic parser in the larger CAD language model project.
* **Supervision.** Training used 56,069 clauses and validation used 2,052. They include the preceding synthetic corpus, 5,000 new complete training designs, 5,200 additional relative-placement clauses and 7,000 isolated paraphrases. The [dataset guide](GENERAL_DATA.md) covers the new designs and contrast pairs. The [training record](results/general/model.json) contains hashes, counts and losses.
* **Optimization.** AdamW used batches of 192, seed 813, an initial learning rate of 0.003 and 0.0008 for the final four epochs. Random masking replaced 3.5% of ordinary nonmeasurement tokens and 18% of commas with the unknown token. The lowest validation loss selected epoch 14. The final run took about 141 seconds with four CPU threads. No cloud compute was used.
* **Shared diameter labels.** The [first expanded run](results/general/first/summary.json) lost accuracy on recessed holes. Its labels gave “outer diameter” two different meanings. The revised network uses the same outer and inner labels for recessed holes and bored bosses. The decoder restores operation-specific parameter names. The revision also added paraphrases, so the measured change combines both interventions.
* **Decoding.** Angles and lengths cannot exchange roles. The model selects the plate clause and ranks valid assignments. The decoder tests up to 32 whole designs per segmentation against graph constraints. Short, split-sentence descriptions with six measurements can have multiple candidate plate and feature boundaries. The decoder compares feasible interpretations. One sentence per feature remains the most reliable input format.
* **Clarification.** The review page asks about competing feasible assignments within two log-score units, ambiguous segmentation, unclear tilt axes, revised assignments or weak scores. The displayed score is uncalibrated. The evaluator scores the initial proposal without answering questions. Check the result even when no question appears.
* **Verification.** The [data audit](results/general/data-check.json) compiled 17,552 new training and validation states and independently rebuilt 54 sampled solid states. The benchmark checks solids for all mixed reference states. Native FreeCAD round trips cover selected examples and tests.

## Run the model

Use the [CPU setup](README.md) and [FreeCAD launcher instructions](FREECAD.md). From the project root, select `general` explicitly. The older `unified` checkpoint and automatic specialist router remain available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/general/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode general --output runs/review
```

Open the generated review.html, inspect each assignment and save reviewed.json. The plan view shows inclined entry and exit ellipses. The Python exporter performs the full solid checks. Use fresh output directories.

```sh
"$py" -m cadbench.cad_request export "$HOME/Downloads/reviewed.json" \
  --output runs/part --edit f1_angle=-25 --edit thickness=19 \
  --edit f2_bore=10 --edit f3_height=7 --edit width=200
"$py" scripts/occt-audit.py runs/part --output runs/audit.json
```

## Reproduce the evidence

The project archive includes weights, results and an offline case explorer in advanced-results.html. The first expanded run is archived under results/general/first with its parser source and a separate general-first.pt checkpoint. The current loader uses the revised label vocabulary. Retraining replaces the current general checkpoint and training record. Use a copy to retain the measured files. The dataset exporter checks the hash of the exact supervised sequences. The benchmark explorer reads the packaged results. The older pilot report intentionally requires its original conversion source hashes. Use the preceding release at revision `3e6de1e` for that historical report.

```sh
"$py" scripts/general-dataset.py runs/data.zip
"$py" scripts/general-report.py runs/benchmark.html
"$py" scripts/verify-general.py
"$py" scripts/general-audit.py
"$py" -m cadbench.general_eval --jobs 4 --output runs/benchmark
make test
# Optional full retraining
"$py" -m cadbench.general
```

Prioritize explicit confirmation of the number of copies and reflection axes. For the next evaluation, use the [five-task voluntary study](ADVANCED_STUDY.md). Keep the checkpoint fixed and reserve new authors for future comparisons. The next geometry extension should represent explicit parent references and local coordinate frames, then stress-test reattachment and compound rotations after edits.
