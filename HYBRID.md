# From a written request to an editable CAD part

4 December 2026

The experiment asks whether a small network can learn which features to build and which dimensions they share. It works reliably on the generator’s familiar language, including unseen combinations of operations. Changing how the request is phrased exposes a large accuracy gap. **Review the interpreted operations and dimensions before using any output.**

## Try a real prediction

Open the [editable FreeCAD prediction](results/hybrid/demo/part.FCStd). Under **Dimensions**, change **Param_p3** from 4.572 to 6 mm and recompute. The central boss, both posts and all four through holes should widen together. The plate dimensions and feature heights should stay fixed. Compare the [original STEP](results/hybrid/demo/part.step) and [edited STEP](results/hybrid/demo/edit-0.step), or inspect the [generated CadQuery program](results/hybrid/demo/part.py).

The [request and interpretation](results/hybrid/demo/recipe.json) come from p00000, a withheld combination. Its diameter was supplied as 0.18 inches. The demonstration uses a larger change than the benchmark edit so the effect is easier to see. Both exported states were checked against the intended recipe. The software keeps intent verification separate from geometric consistency.

The project archive includes two offline HTML pages. Open **hybrid-results.html** to filter all predictions and inspect mistakes. Open **hybrid-gallery.html** to rotate eight reference designs, compare edits and download native and STEP files. The separate dataset archive contains all reference designs.

## What the model learned

This is a **113,422-parameter neural parser trained from scratch**. It is an experiment toward the larger CAD language model. Its output is a short sequence of operations and dimension references. It handles plates and disks, central features, axial pairs and four-position patterns. Layout formulas are fixed. It cannot create arbitrary sketches, learn new placement rules, reconstruct arbitrary feature trees, slice parts or judge printability.

1. A deterministic parser reads explicitly unit-labelled decimal lengths in mm, cm or inches. Each measurement gets a slot in mention order. Up to nine slots are available. The network sees the words and measurement positions. The actual values stay outside the network.
2. Two convolutions and a self-attention layer encode the prompt. Four queries select operations and nine select dimension references. Reusing a reference makes a relationship editable. Equal numeric values alone do not create a relationship.
3. The decoder maximizes the joint score over legal operation layouts and assignments using every supplied measurement. The compiler binds the numbers, applies geometry guards and constructs the feature graph. A command such as `Set @3 to 6 mm` changes a specific slot deterministically. Free-form edit interpretation was outside this test.
4. The exporter writes ordinary editable FreeCAD Part features, expressions, a CadQuery script and STEP. No predicted Python is executed. Unsupported language can still produce a plausible but incorrect part.

See the [network and decoding algorithm](HYBRID_MODEL.md), [geometry grammar](HYBRID_GEOMETRY.md), [data conventions](HYBRID_DATA.md) and [native verification](HYBRID_NATIVE.md).

## Measured results

A success requires the intended solid in the original state **and** after the requested edit. Every rejected or mismatched case stays in the denominator. Independent decoding takes each output’s best score without joint constraints. Retrieval copies the closest fitting recipe by cosine similarity of normalized words and word pairs, restricted to the same measurement count. All methods receive the same measurements.

| Evaluation set | Requests | Joint decoder | Independent | Retrieval |
|---|---:|---:|---:|---:|
| Unseen operation combinations | 432 | 432 (100.0%) | 414 (95.8%) | 0 (0.0%) |
| New dimensions | 224 | 224 (100.0%) | 217 (96.9%) | 190 (84.8%) |
| Alternate wording | 224 | 18 (8.0%) | 6 (2.7%) | 15 (6.7%) |
| Hand-written requests | 24 | 2 (8.3%) | 0 (0.0%) | 8 (33.3%) |
| Validation, used for selection | 216 | 216 (100.0%) | 212 (98.1%) | 0 (0.0%) |

Joint decoding produced legal recipes for all 1,120 nontraining prompts. It recovered 18 more unseen-combination designs than independent decoding. Retrieval cannot supply a combination absent from its library, which explains the zero on that split. On hand-written language retrieval won by six requests. The sample is too small to establish general superiority.

Only 147 of 224 alternate phrasings and 13 of 24 hand-written prompts produced a valid nominal solid with joint decoding. Of those, just 18 and two respectively matched the reference. Across all three methods and all splits, no differing recipe recovered the target geometry and no nominal match was lost after the tested edit. The [full table](results/hybrid/scores.json) separates grammar validity, valid solids, original shape, edited shape and exact recipe.

**Why the difference matters.** On alternate wording the network chose the right operation sequence 118 times, but only 18 of those also assigned every dimension correctly. In p00664 the request lists depth before width. The model assigns depth to width, thickness to depth and also changes holes into posts. All 110 alternate requests containing only familiar words missed the exact recipe. A warning about unknown words alone would miss those errors. In the hand-written c000 request a round spacer became a rectangular plate. The [individual scores](results/hybrid/scores.jsonl) retain these failures.

The [earlier language model](PILOT.md) missed all 108 generation targets. That task required Python generation on a different dataset. The results cannot establish a percentage improvement over that model. The two baselines above are directly comparable. This experiment also leaves the earlier community reconstruction grades unchanged.

## Data and verification

* The seeded generator produced 18 designs for each of 148 operation combinations. Of 112 fitting combinations, each supplied 14 training requests, two new dimension tests and two wording tests. A separate 12 combinations selected the checkpoint. The main test holds out 24 more combinations. All primitive operations and layout rules are familiar.
* Fitting used 1,568 examples with 1,104 distinct normalized texts. The new dimension split repeats a fitting text in 105 of 224 cases. The 432 unseen-combination examples use 306 distinct normalized texts. None repeat a fitting text. Scores count designs, so correlated templates limit generalization.
* Another 24 [hand-written prompts](results/hybrid/challenge.txt) were prepared with reference recipes before scoring. They use the same supported design space and were written within this project. They are a small stress test. No external user study, community training files or physical prints were involved. The [review record](results/hybrid/review.json) pins the exact local experiment and fitting IDs. Broader training approval remains false.
* Each reference is checked at its supplied dimensions and after one explicit change. CadQuery construction is compared with an independent profile-based OCCT construction and volume checks. FreeCAD saves and reopens the native file, recomputes each state and transfers it through STEP for comparison. The implementations share the OCCT kernel. They can share errors. A single edit cannot establish every parameter relationship.
* Equal volume can hide a real edit. In p00130 a larger hole removes the volume added by four larger posts. The generator now checks actual shape differences in that case. The run retained 130 completed rows and resumed after the correction. The duplicate audit compares placed solids with matching bounds and does not group rotations, scaling or similar topology.
* Before scoring, the evaluator checks input alignment and hashes, replays both neural decoders and verifies all target graphs and native STEP evidence. An identical recipe with identical dimensions and edit reuses its verified reference. Other legal predictions are built and compared in both states where possible. These alternatives receive no separate native export claim. See the [audit](results/hybrid/audit.json), [native run](results/hybrid/native.json), [challenge run](results/hybrid/challenge-native.json) and [per-design evidence](results/hybrid/evidence.jsonl).

## Time and cost

One CPU run on an Intel Core i7-9750H used three PyTorch threads, seed 73 and 28 epochs. Validation loss selected epoch 24. Fitting and validation took 128.2 seconds and the training runner took 132.7 seconds including checkpoint replay and prediction. The [training log](results/hybrid/model.json) includes losses, versions and hashes. This is one seed on a shared machine.

The resumed generator checked the remaining 2,534 designs in 322 seconds. Native verification of the 2,664 generated references took 706 seconds using four workers initially and seven later. That includes waiting for upstream rows and auditing hashes. The separate 24-request native run took 13 seconds. Stages overlapped, so adding these durations would overstate elapsed time. All 2,688 editable references passed in both states. The audit found no duplicate placed solids among 5,376 states, including 2,698 pair comparisons with matching bounds.

No GPU, cloud rental or paid API was used. External spend was **$0**. Electricity and local hardware costs were not measured. These timings apply to the small parser only.

## Run locally

Follow [setup](README.md) and [FreeCAD configuration](FREECAD.md). The project ZIP supplies the hybrid checkpoint. Earlier experiments have separate training instructions. A source-only checkout can regenerate the checkpoint with the commands below. Use fresh output paths.

```sh
make setup
make doctor
make hybrid-demo OUT=runs/example
.venv/bin/python -m cadbench.hybrid --recipe runs/example/recipe.json \
  --edit 'Set @0 to 110 mm' --output runs/wider
.venv/bin/python scripts/replay-hybrid.py
# Also check the downloaded dataset, adjusting the path as needed
.venv/bin/python scripts/replay-hybrid.py --dataset ../hybrid-cad-dataset.zip
```

For your own prompt run `.venv/bin/python -m cadbench.hybrid 'YOUR REQUEST'` to inspect the interpretation. Repeat with `--output runs/my-part` for export. To correct a saved prediction, edit its tokens and values in a copy of recipe.json and supply it with `--recipe`. Each supplied edit starts from nominal. Check the actual result and all dimensions.

To regenerate the experiment from the project root, start with unused run directories. The training and native stages can run independently after data preparation.

```sh
make hybrid-data JOBS=4
make hybrid-train JOBS=3
make hybrid-native JOBS=4
make hybrid-evaluate JOBS=4
make hybrid-demo CHECKPOINT=runs/hybrid-model/model.pt OUT=runs/new-example
.venv/bin/python scripts/hybrid-gallery.py --output runs/gallery.html
.venv/bin/python scripts/hybrid-report.py --runs runs runs/new-results.html
.venv/bin/python scripts/package-hybrid.py runs/references.zip
```

The fresh scores go to `runs/hybrid-scores` and the archive audit goes to `runs/hybrid-audit`. Omit `--runs runs` to render the published snapshot. Native file timestamps and training results can vary. Replay checks the exact distributed checkpoint and can reject a different run. Regenerating geometry requires the full CAD environment.

## Release checks

The clean checkout passed all 166 unit and integration tests. After adding checkpoint replay to scoring, the nine model and pipeline tests passed again, including rejection of an altered prediction. The replay utility compares both decoders for every nontraining ID. Its optional dataset check verifies archived recipes, graphs, CAD file hashes and archive integrity. It does not rerun geometric comparisons. Use the full regeneration commands for that.

## Recommended next experiment

Keep this checkpoint and benchmark fixed. Collect independently written descriptions with reviewed operation and dimension labels, especially reordered measurements, shared dimensions, omissions and unsupported features. Hold out authors as well as operation combinations. Compare retrieval, the neural parser and a combined candidate ranking method on this language test. Train a second parser with varied wording and test a policy that asks for clarification when it cannot reliably bind a dimension. Report how often it answers, how often accepted answers match both solids and how often it silently accepts an incorrect design. Keep the current challenge as a diagnostic once it has informed development.

After that, test learned offsets and a wider operation vocabulary against fresh reference parts. The present failures give little evidence that moving immediately to 100 million parameters, multiple experts or image inputs would solve the language problem.
