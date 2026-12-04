# Phase 1 reconstruction and first CAD language model

4 December 2026

The importer preserved all previous community matches and added 15. The first small language model exposed a separate problem. It can learn familiar construction sequences while getting dimensions wrong. Use explicit parameter handling and geometric checks before investing in a larger model.

## Try the repaired FreeCAD example

Open [the reconstructed plate](results/phase1-pilot/plate/part.FCStd). Select **Dimensions** and change **Param_Pad_Length** from 8 mm to 8.4 mm. Recompute. The blind pocket should stay on the top face, and both the chamfer and the bottom fillet should remain valid. Compare with [the taller STEP](results/phase1-pilot/plate/edit-1.step) or [the original PartDesign document](results/phase1-pilot/plate/original.FCStd). This is a project-authored fixture. Regenerate older conversions to benefit from the repair.

## Real designs

| Sample | Previous graded | Current graded | Both Grade B edits passed | Additional snapshots | Any verified geometry |
|---|---:|---:|---:|---:|---:|
| Community, 276 | 52 | 67 | 63/64 | 156 | 223 |
| SnakeOilXY, 50 | 1 | 1 | 1/1 | 30 | 31 |
| LulzBot TK-0, 39 | 7 | 7 | 5/7 | 26 | 33 |

Community reconstruction rose from **18.8% to 24.3%**. FreeCAD contributed 64 Grade B files out of 255. CadQuery retained three Grade A scripts out of 21. The 15 gains comprise two servo parts and 13 related sprockets. All had already passed saved-solid recovery, so total geometry coverage stayed at 223/276. The improvement is editable reconstruction. No previously graded source was lost.

Of 128 community changes, 126 passed. All 49 previously graded FreeCAD files passed both changes with the same controls and values as before, up from 39. The formerly failing SnakeOilXY part also passed both changes. That repairs all 22 previously failed trials across those two samples. Of the 15 newly reconstructed community files, 14 passed both edits. Neither Pad length change on the new servo shaft bolt produced a conclusive geometry change, so both trials remain unsuccessful.

On the fresh LulzBot sample the importer gained no nominal matches. Five of seven graded files passed both changes, up from four. Eleven of 14 individual changes passed. This modest transfer result and the concentration of community gains in two families limit generalization claims.

The [paired results](results/phase1-pilot/comparison.json) compare with release 25a4417. The [file inventory](results/phase1-pilot/evaluation.jsonl) preserves unsuccessful cases and records each source once. A graded reconstruction must reproduce nominal geometry and pass reimport through both generated formats. Grade A also requires reference-backed changes. Grade B can preserve only part of the editable history. Passing both ±5% probes means the reopened native document and reimported generated program agree for one changed control. They can share a mistake. These probes never promote Grade B to Grade A.

The [finish repair](FINISH.md) stabilizes FreeCAD edge references and follows a verified planar end face when a Pad changes length. The [mixed history reader](MIXED.md) reconstructs connected Part and PartDesign branches, including MultiFuse, mirrors, compound tools and grooves. Some inputs contribute only saved planar outlines. Their original generators remain unknown. A passing geometry comparison does not establish printability.

The community and SnakeOilXY samples both informed development. The new [LulzBot TK-0 sample](results/phase1-pilot/tk.jsonl) contains all 39 qualifying regular FCStd files up to 2,000,000 bytes from [one pinned repository](https://github.com/normandc/Lulzbot-TK-0/tree/1f3f0d3aaa96b30c45b7262d65a94575db21eac0). Selection used paths and sizes. We checked hashes against all earlier inventories and did not tune the importer on this sample. A single repository has correlated designs and cannot establish a population success rate.

Snapshot counts show only additional files with verified placed solids and no graded history. The [recovery procedure](RECOVERY.md) verifies saved geometry after native and STEP transfer. Earlier snapshot measurements were reused unchanged for the two development samples. On TK-0, 33 of 39 snapshots passed including any overlap with graded files. Six failed, including one timeout. The conversion worker budget was raised from 420 to 900 seconds for complex profiles. Results measure the new implementation under that budget. The snapshot worker retains its separate 150-second limit.

All 147 automated tests passed. The [original 73-file regression](results/phase1-pilot/regression/combined.json) is identical by source and result to release 25a4417. It retains 50 Grade A solids, three Grade B solids and five placed scenes. All 468 reimport comparisons, 1,040 repeated edits and 136 scene checks passed. The [implementation manifest](results/phase1-pilot/measured-code.json) preserves the exact module hashes used for real-file conversion. Two independent modules subsequently changed to correct a synthetic loft and the language model evaluation. The report checks the conversion modules against the measured hashes.

The first synthetic run found one pedestal whose two conical sections collapsed into a single taper. We changed that validation design and both edits, preserved the other 119 successful conversions and reran all reimports, target comparisons and duplicate checks. The generator now excludes that degeneracy.

## Dataset admission

The [expanded generator](SYNTHETIC.md) produces 120 nominal designs and 240 edits across ten families. The 360 rows include the previous 180. Do not concatenate the two releases. Each target was compared to a separately constructed reference. These checks share OCCT. The [audit](results/phase1-pilot/synthetic-audit.json) also checks for coincident reference solids in their saved positions.

I restricted training to project-authored procedural data for this local experiment. The [review record](results/phase1-pilot/local-review.json) pins the generator and the exact dataset digest and lists eligible fitting IDs. I checked all prompts and completions against the ten templates, seeded dimensions and edit instructions. No downloaded CAD geometry or upstream code enters fitting. The importer keeps repository and file license information separate. Unresolved ownership, conflicting notices and redistribution terms still require review before broader use. The raw records retain their default exclusion from general training. No license or general release permission was assigned.

| Use | Rows | Design families |
|---|---:|---|
| Fit weights and tokenizer | 180 | Ten nominal examples and their edits from each of six families |
| Test new dimensions | 36 | Last two nominal examples and both edits per training family |
| Select checkpoint | 72 | Recess and pedestal |
| Test unseen families | 72 | Rail and tray |

The [actual assignments](results/phase1-pilot/assignments.jsonl) refine the generator's proposed 216-row training split. A nominal example and its edits always stay together. The new-dimensions test measures new combinations of dimensions. Individual numbers can recur. Test rows never update weights or choose the checkpoint.

## Model experiment

The [training code](cadbench/tiny_cad.py) reuses the project's dense decoder with random initialization, rotary positions, four attention heads, RMS normalization, SwiGLU and tied input and output embeddings. It has three layers, width 128, feed-forward width 320 and a 768-token context. The tokenizer learns repeated words only from fitting rows, splits digits individually and falls back to UTF-8 bytes. The objective is next-token cross-entropy on the completion and end marker. Prompt and padding positions have no direct loss.

AdamW uses batches of eight, gradient norm clipping at one and cosine decay from 0.002 to 0.0002 over 32 epochs. The saved weights minimize validation loss. Reloading must reproduce that loss. Greedy decoding uses a key/value cache checked against the full decoder. There is one attempt per prompt and a 320-token output limit. The checkpoint contains inference weights and vocabulary. This experiment used a local CPU and no rented GPU.

The [measured run](results/phase1-pilot/model.json) used **613,760 parameters** and 372 vocabulary entries. The fitting split contained only 22,263 target tokens per epoch. Training took 224 seconds on three CPU threads and the complete measured run took 346 seconds including evaluation. These timings exclude development, retries and CAD dataset preparation. No cloud spending was incurred.

Validation loss fell from 5.812 at initialization to **2.902 at epoch 3**, then rose to 4.586 at epoch 32. The early checkpoint produced no complete parseable Python programs on the 108 held-out generation prompts. The final epoch is a separate diagnostic. It reached 96.4% teacher-forced token accuracy on new dimensions, yet every solid it produced there had incorrect bounds. Both checkpoints missed every held-out target. Even the 18 training prompts sampled for diagnosis yielded no matching geometry.

| Final epoch, one attempt per prompt | Prompts | Completed and parsed | Valid solid | Matching geometry |
|---|---:|---:|---:|---:|
| New dimensions, design | 12 | 12 | 10 | 0 |
| New dimensions, edit | 24 | 24 | 23 | 0 |
| Unseen families, design | 24 | 0 | 0 | 0 |
| Unseen families, edit | 48 | 7 | 0 | 0 |

The first training attempt exposed a PyTorch inference-mode error during decoding. We corrected it, added a regression test, and reran training and evaluation from scratch. The published measurements come from one complete run with the same seed and training schedule. The selected and final weights are experimental artifacts. Neither is suitable for unattended design.

Teacher-forced accuracy gives the decoder the preceding correct tokens. Free generation uses its own earlier predictions, so errors can accumulate. The evaluator parses completed predictions as Python, then uses a restricted static CadQuery reader. It never executes model-generated Python. A geometry match means the reconstructed single solid agrees with the validated target under the project comparison. Unsupported syntax can reject an otherwise usable program. Matching shape alone does not prove that parameter relationships survived. Treat all predictions as untrusted text.

The rule baseline reads the explicit assignment request and replaces that one numeric literal in the provided program. It applies only to the generator's fixed edit wording. Its exact matches inherit the target's validation. It reproduced all 72 held-out edit targets exactly, including 48 from unseen families, because the nominal program and named assignment were supplied. It cannot design a new part.

### Dimension substitution experiment

After inspecting the generation failures, I tested [a separate rule](scripts/bind-dimensions.py). It learns fixed wording patterns and numeric slots from the 60 nominal fitting examples. For edits it also checks the supplied starting program and applies the requested new value. It replaces only the predicted numeric declarations. It never takes missing operations from the target.

On new dimensions in familiar families, this recovered **34/36 exact programs and matching solids**, including all 24 edits. Simply substituting the same dimensions into the first matching fitting template reproduced **36/36** targets exactly. The wording matcher declined all 72 unseen-family prompts. These [exploratory results](results/phase1-pilot/binding.json) were developed after inspecting failures. They measure the value of explicitly carrying dimensions through a fixed prompt format. They do not establish general language understanding or add to the raw model score.

## Reproduce

Follow [local setup](README.md) and use fresh output names. The training command checks the reviewed data digest and fitting IDs. Changed data requires a new review. The inference command returns JSON containing unverified text. The downloadable project archive includes both checkpoints in its weights directory. In a source checkout, training creates model.pt and last.pt in the chosen run directory. The numeric reports and expected checkpoint hashes are in [model.json](results/phase1-pilot/model.json).

To inspect dimension substitution on the archived final checkpoint, run this from the extracted project after setup. Omit the checkpoint argument to use the matching fitting template. The result still requires geometry validation.

```sh
.venv/bin/python scripts/bind-dimensions.py --checkpoint weights/last.pt \
  --prompt 'Start with an origin-centered 72 × 68 × 15 mm box along X, Y and Z. Cut a centered rectangular opening through Z, leaving 6 mm walls.'
```

To reproduce the experiment and regenerate the published dashboards, run the following commands. The dashboard commands read the published numeric evidence. A new training run writes its own report and predictions to the chosen output directory.

```sh
make pilot-synthetic OUT=runs/synthetic-v2 JOBS=3
make pilot-train OUT=runs/model
.venv/bin/python -m cadbench.tiny_cad generate runs/model/model.pt 'Make a centered rectangular frame 72 by 68 by 15 mm with 6 mm walls.'
.venv/bin/python scripts/model-report.py results/phase1-pilot runs/predictions.html
.venv/bin/python scripts/bind-dimensions.py
make pilot-report OUT=runs/coverage
make test
```

To measure new conversions, use the commands below. The pinned fetcher verifies Git object identity and SHA-256. Add `--offline` when the local caches are populated. The report joins new results with the published baseline and snapshot evidence. To regenerate the TK-0 baseline, use a separate checkout of 25a4417 with the updated corpus runner and the same TK-0 inventory. Reproduce the original 73-file regression with the pinned inputs in [the milestone guide](MILESTONES.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs/measured
$py -m cadbench.corpus --cache runs/community-cache --output runs/community-v2 --reviewed-edits --companions --scenes --jobs 3 --timeout 900
$py -m cadbench.corpus --cache runs/printer-cache --inventory results/phase1-community/holdout.jsonl --output runs/printer-v2 --jobs 2 --timeout 900
$py -m cadbench.corpus --cache runs/tk-cache --inventory results/phase1-pilot/tk.jsonl --output runs/tk-v2 --jobs 2 --timeout 900
for sample in community printer tk; do
  cp "runs/$sample-v2/report.json" "runs/measured/$sample.json"
  $py scripts/community-edits.py "runs/$sample-v2" --output "runs/$sample-probes" --jobs 2
  cp "runs/$sample-probes/report.json" "runs/measured/$sample-edits.json"
done
$py scripts/pilot-report.py --reports runs/measured --dashboard runs/measured/coverage.html
```

## Next decision

Defer the 100-million-parameter run. A larger checkpoint alone would leave the data and measurement problems unresolved.

1. Predict a short operation sequence with named references to dimensions. Parse units and bind explicit numeric values outside the decoder. For simple edits, preserve the existing program and predict only the requested change.
2. Add varied phrasing, operation combinations and independently verified edits. Keep a fresh set of families and authors untouched until the design and scoring rules are frozen.
3. Compare against the assignment and template baselines on exact geometry, dimensional correctness and repeat edits. Increase training scale only after demonstrating useful generalization on unseen designs.
