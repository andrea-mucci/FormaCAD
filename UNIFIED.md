# One neural model for editable plates

Open the [interactive example](results/unified/example/review.html) locally. Change the plate width and watch the four counterbores move with the edges. Change `f1_diameter` and the centre countersink follows the mounting holes. The [FreeCAD document](results/unified/demo/part.FCStd), [CadQuery program](results/unified/demo/part.py) and [nominal STEP](results/unified/demo/part.step) contain the original design.

The shared model reads a complete description and predicts the operation, measurement roles, edge or centre anchors and reflection for each clause. One checkpoint handles all eight operation labels. This is a 46,494-parameter neural semantic parser trained from random initialization. The planned 100M language model, arbitrary CAD histories and slicer optimization remain future work.

## Measured performance

| Evaluation | First shared model | Retrained shared model | Recorded specialists |
| --- | ---: | ---: | ---: |
| Unseen operation combinations, 60 designs across 12 combinations | 60/60 | 60/60 | — |
| Reserved synthetic wording | 12/60 | 47/60 | — |
| Separately AI-authored mixed prompts | 7/16 | 11/16 | — |
| Historical absolute placement | 2/144 | 141/144 | 140/144 |
| Historical relative placement | 15/88 | 73/88 | 85/88 |
| Historical counterbores and countersinks | 0/96 | 90/96 | 66/96 |
| All historical cases | 17/328 | **304/328** | 291/328 |

On the mixed sets, geometry checks improved the retrained model from 115 to **118 of 136**. Four proposals changed, three became correct and one remained wrong. One prompt was rejected. Seventeen returned designs failed the intended geometry check. Only 113 matched the exact parameter graph and bindings. Five more passed the tested edits with different representations, which may diverge under other edits.

On historical cases, the shared model gained 34 successes and lost 21 against the specialists. Prefer the relative placement specialist for its original task. The shared model is most useful when combining feature types. These are limited synthetic and AI-authored benchmarks. Repeated language patterns and simple placements make them easier than unrestricted design requests.

A success requires the intended nominal solid and every requested edit. Rejections count as misses. The first model assumed stock came first. The second learned from additional training language and selects the stock clause by its operation scores. The comparison measures the combined change. The earlier specialist results informed this revision, so treat these reruns as development benchmarks. No human accuracy has been measured.

The [mixed benchmark](results/unified/summary.json) covers 136 designs and 346 nominal or edited states. Each reference graph is built and compared to a separately constructed workplane solid. When a prediction reproduces the exact request and mention bindings, that same checked build supplies its geometry result. Other predictions are rebuilt and compared after mapping edits by measurement occurrence. [Per-case predictions](results/unified/scores.jsonl) retain warnings, rejected interpretations and errors. The [original run](results/unified/baseline/summary.json) and [historical comparison](results/unified/transfer.json) are included.

The [overlap audit](results/unified/overlap.json) compared token sequences after masking numbers and before replacing unknown words. The combination test reused 61 of 240 clauses. The wording and separate-author sets reused zero complete clauses. Shorter phrases can still recur. Nine historical prompts could not be tokenized and counted as failures.

The [training audit](results/unified/data-check.json) compiled all 12,857 nominal and edited states in the generated training and validation sets. It rebuilt a stratified sample of 54 training states as solids. The additional replay clauses supervise language only. The separate [export audit](results/unified/audit.json) read all four example STEP files directly through OCP. Native FreeCAD export was tested on selected examples. All geometry paths use the OCCT kernel family.

## Run locally

Follow the [project setup](README.md) for the CPU environment and the [FreeCAD launcher](FREECAD.md) for native export. Run the following from the project root. Choose fresh output directories. The historical automatic router remains unchanged. Explicit unified mode always uses the shared checkpoint.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.cad_request propose \
  'Plate width 140 mm, depth 90 mm, thickness 12 mm. Counterbore, mirror across both axes, left inset 15 mm, bottom inset 14 mm, bore diameter 6 mm, mouth diameter 12 mm, recess depth 4 mm. Countersink 90 degrees, single, center x 0 mm, center y 20 mm, reuse previous bore diameter, reuse previous mouth diameter. Horizontal slot, single, center x 0 mm, center y -20 mm, length 38 mm, width 8 mm. Round boss, mirror left and right, center x 42 mm, center y 0 mm, diameter 16 mm, height 6 mm.' \
  --mode unified --output runs/my-review
```

Open the generated review.html. Check the plan view, depths, operation types, shared dimensions and anchors. Save the reviewed JSON and supply its location below. Each edit starts from the nominal design.

```sh
"$py" -m cadbench.cad_request export "$HOME/Downloads/reviewed.json" \
  --output runs/my-part --edit width=160 --edit f1_diameter=7 --edit f3_length=45
"$py" scripts/occt-audit.py runs/my-part --output runs/my-audit.json
```

Use a separate sentence for the rectangular plate and each feature group. Label every signed decimal measurement in mm, cm or inches. State X and Y, origins, reflections and all sizes explicitly. Use a single link word such as “reuse previous diameter” for each field shared with the preceding feature. Specify a countersink by recess depth or an explicit 90 degree included angle. See the [geometry contract](UNIFIED_GEOMETRY.md) for edge conventions, clearance limits and the supported features. The editor can express additional parameter links manually.

## Training and decoding

The [dataset guide](UNIFIED_DATA.md) explains split construction, label alignment and provenance. The [model record](results/unified/model.json) includes hashes, losses and timing. The final run took about 50 seconds on the local CPU with three PyTorch threads. No cloud instance was used.

* The tokenizer copies numeric values through decimal unit conversion. It replaces each mention with a measurement or link marker. The network sees words, commas and markers. It cannot infer omitted dimensions.
* A 48-dimensional embedding feeds three residual convolutions of width five. Token logits classify measurement roles. Max pooling feeds operation, X origin, Y origin and reflection heads. All clauses share weights. The decoder enforces cross-clause links.
* Training used 23,829 clauses, including 6,400 from earlier training generators. The vocabulary uses training text only. AdamW used a learning rate of 0.003, batches of 192 and 2.5% random masking of nonmeasurement tokens. Cross-entropy ignores unused heads. The lowest loss on 1,049 validation clauses selected epoch 14 of 14.
* The decoder selects one eligible plate clause, ranks legal field permutations and combines them with placement scores. It checks up to 32 whole designs in score order against dimension, link and clearance rules. The first feasible candidate goes to review. It never changes a supplied number to make a design fit. A different assignment can still change its meaning. The displayed score is a geometric mean of selected head probabilities, without calibration.
* Constraint checks can catch an impossible depth or collision. They cannot prove that a feasible interpretation matches the writer's intent. Verify every proposal, including high scores. Full solid checks run at export.

## Reproduce and extend

Run training and evaluation in a copy if retaining the packaged evidence. Training replaces the shared checkpoint and model record. The mixed benchmark replaces its summary and predictions. The historical comparison requires a fresh directory.

```sh
mkdir -p runs
"$py" scripts/unified-dataset.py runs/training.zip
"$py" -m cadbench.unified
"$py" scripts/check-unified-data.py
"$py" scripts/unified-overlap.py
"$py" -m cadbench.unified_eval --jobs 4
"$py" -m cadbench.unified_transfer --jobs 4 --output runs/transfer
make test
```

For voluntary human evaluation, generate the offline eight-task form with `"$py" scripts/feature-study.py --output runs/study.html`. Score consented responses locally with `"$py" scripts/feature-study.py --unified --output runs/human-scores path/to/answers.jsonl`. The form covers relative placement and recessed holes. Keep individual replies private.

Next, collect fresh descriptions of mixed parts, reserve entire authors for evaluation and measure when the model should ask for clarification. Train on more varied phrasing, especially coordinate frames, reflections and links. Keep advanced placement prediction as a release requirement when expanding to arbitrary planes, transformations and dependent feature histories. Add those operations to the supervised graph and test their behaviour after edits before expanding model size.
