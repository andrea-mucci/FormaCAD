# Transformer attention, compound rotations and attached cuts

Open the [editable example](results/frame/example/review.html) to inspect the proposed part. Increase the plate width and watch the bosses and their cuts move together. Change either rotation angle to move the exit of the inclined hole. The [FreeCAD document](results/frame/demo/part.FCStd), [CadQuery program](results/frame/demo/part.py) and [STEP file](results/frame/demo/part.step) represent the same nominal design.

## Results

| Frozen evaluation | Designs | Previous model | Matched CNN | Transformer |
| --- | ---: | ---: | ---: | ---: |
| Historical absolute placement | 144 | 143 | 144 | 142 |
| Historical recessed holes | 96 | 96 | 96 | 96 |
| Historical relative placement | 88 | 85 | 85 | 85 |
| Unseen combinations | 60 | 60 | 60 | 60 |
| Earlier reserved wording | 60 | 60 | 58 | 52 |
| Earlier AI descriptions | 16 | 15 | 14 | 15 |
| Inclined holes and bosses | 48 | 48 | 48 | 48 |
| Advanced AI descriptions | 16 | 15 | 15 | 15 |
| Earlier contrast pairs | 20 | 17 | 17 | 16 |
| **Earlier subtotal** | **548** | **539** | **537** | **529** |
| New reserved wording | 36 | 0 | 22 | 15 |
| New AI descriptions of rotations and attachments | 16 | 0 | 16 | 16 |
| New reflection pairs | 16 | 10 | 14 | 15 |
| **Total** | **616** | **549** | **589** | **575** |

**Keep the CNN as the primary candidate for mixed designs.** The transformer had lower validation loss and stronger raw clause classification, but solved 14 fewer complete designs in the frozen comparison. It solved nine cases the matched CNN missed and lost 23 in the other direction. On the new reflection pairs, both solved seven complete pairs out of eight. The earlier model solved four.

The 616 designs cover 1,718 nominal and edited states. The transformer rejected six prompts and returned six incorrect proposals without a question. The matched CNN rejected six and returned three incorrect proposals without a question. Always review copy counts, axes, anchors and attachments. The older model still had the highest original score on the earlier 548 cases.

Prediction over the 616 prompts took 3.86 seconds for the previous model, 3.91 for the matched CNN and 4.32 for the transformer in one local single-thread run. These figures exclude solid construction and checkpoint loading.

Every pass requires the intended solid at its original dimensions and after every requested edit. Rejections count as misses. The [summary](results/frame/summary.json) contains paired wins, refusals, review questions and inference times. The [case records](results/frame/scores.jsonl) retain the prompt, intended edit probes, each proposal and its result. The project ZIP includes a searchable comparison in frame-results.html.

The first 548 cases are development benchmarks. The new 68 cases include reserved synthetic phrasing, independently AI-authored descriptions and eight pairs that change only the reflection instruction. The earlier checkpoint cannot represent compound rotations or explicit parent links. The comparison between the two new encoders is the relevant architecture test. Both used one seed. More seeds and human descriptions are needed to estimate how reliably their differences transfer.

## Coordinate checks and generalization

The frozen comparison exposed X and Y swaps. The optional coordinate check looks for two uniquely labelled measurements in the same clause. It can reverse a two-way assignment error, preserve separate bindings when the values are equal, and revalidate the graph. It asks the user to confirm the correction. If the corrected graph is invalid, the proposal is rejected. Ambiguous phrases and omitted coordinates still need review.

| Evaluation | CNN | CNN with check | Transformer | Transformer with check |
| --- | ---: | ---: | ---: | ---: |
| Original suite reused for development | 589/616 | 604/616 | 575/616 | 604/616 |
| Fresh AI coordinate prompts | 16/16 | 16/16 | 15/16 | 15/16 |

The check recovered 15 CNN designs and 29 transformer designs without losing a pass. It made no changes on the small fresh probe, so that probe provides no independent evidence of the size of the gain. Use the smaller checked CNN for now. Keep the transformer experimental until repeated seeds and unseen human instructions show a benefit on complete editable parts.

The [follow-up results](results/frame/axis-summary.json) keep the original scores separate. The check was developed after looking at failures on the original suite. The [additional coordinate probe](AXIS_PROBE.md) was separately authored without inspecting predictions or the correction code. Its 16 designs have 102 independent edits. Unchanged requests and bindings reuse their verified outcomes. Changed predictions and fresh cases receive geometry checks. Neither model was retrained for this follow-up.

In a separate [invariance check](results/frame/invariance.json), both models returned identical editable requests for every one of the 68 new cases when lengths were converted between units or the plate clause was moved to the end. Consistency includes incorrect predictions. Unit conversion is deterministic, and the parser processes clauses independently.

## What is learned

The model is a small bidirectional semantic parser. It predicts measurement roles, operation type, anchor choices, reflection and a parent reference label. It reads one clause at a time. The decoder combines these predictions into an editable graph and copies signed measurements with explicit units. It uses the written parent reference, asks for confirmation when the neural label disagrees and rejects forward or invalid links. Geometry constraints check up to 32 candidate designs per segmentation. The editor shows copy counts and the parent of each attached cut.

For clear reflection phrases, the decoder enforces the stated direction and flags disagreement. For other wording, it uses neural reflection scores and asks about uncertain copies. The [raw label report](results/frame/raw.json) measures the neural heads before graph decoding on the three new sets. Its exact clause count requires every supervised head and all measurement roles to be correct. It also reports repeated training clauses before inference normalization. A geometry pass can therefore differ from a raw label pass.

Across the 250 new evaluation clauses the transformer predicted all supervised labels correctly on 190, compared with 165 for the CNN. On the 51 explicit parent mentions the transformer classified 50 correctly and the CNN classified all 51. Both decoders follow the written reference. None of these 250 whole clauses occurred verbatim in token supervision before inference normalization. Shorter phrases and structural patterns recur.

### Matched training runs

* Both runs started from random weights and used the same 69,509 training clauses, 2,743 validation clauses, vocabulary, targets, batches, masking, optimizer and decoder. The training records include matching supervision hashes.
* The [CNN control](results/frame/cnn.json) uses three residual one-dimensional convolutions with 48 channels. The [transformer variant](results/frame/transformer.json) retains two local convolutions and replaces the third with one pre-normalized transformer encoder block. It uses sinusoidal positions, four attention heads, a 96-unit GELU feed-forward network and 5% dropout. Padding is masked in attention and pooling. The parameter counts differ.
* Both use token classification and max-pooled clause classification. Cross-entropy ignores irrelevant targets. AdamW uses batches of 192 grouped by length, gradient clipping at 2 and a learning rate of 0.003 reduced to 0.0008 for the final four epochs. Validation loss selects a checkpoint from 14 epochs. Seed 613 controls initialization and a separate random stream keeps batch order and input masking matched.
* Both selected epoch 14. The 57,404-parameter transformer trained in 266 seconds and the 49,916-parameter CNN in 131 seconds. Both ran concurrently on the local CPU with four PyTorch threads each. These timings include generating supervision and reflect contention. No cloud instance was used.
* This experiment tests the transition to attention within a clause. A future graph decoder could attend across the whole design, point to parent features and generate longer dependent histories. The planned 100M-parameter generative model remains a later stage.

## Geometry and limits

The [geometry contract](FRAME_GEOMETRY.md) defines three new operation types, bringing the total to 15. Compound holes rotate the downward direction about global X and then global Y, each within ±35°. Use that order in the description. Parent references count all earlier feature groups, excluding stock. Text supports first through fourth or the immediately previous feature. The parent must be a plain round boss. Its children can be offset through-holes and blind pockets. They inherit reflected placements and their local offsets reflect with the parent. Multiple children must clear each other.

The example exercises an intervening operation between a parent and its two children. The [export record](results/frame/demo/result.json) checks the original and six independent edits to width, boss height, both rotation angles, pocket offset and plate thickness. The [direct STEP audit](results/frame/audit.json) checks the exported solids. Project-generated FreeCAD and CadQuery files retain the parent relationships on reimport. Arbitrary face attachment, freely oriented parent planes, nested child hierarchies and printability checks remain outside this milestone.

The [training audit](results/frame/data-check.json) compiled 11,586 new training and validation states and independently rebuilt 58 sampled states. In evaluation, the original historical constructors supply the specialist targets. Mixed cases use separately constructed CadQuery references and graph builds. Identical requests and measurement bindings share geometry checks. Exact graph matches reuse the checked reference graph build. Nonidentical predictions receive the edit at the corresponding measurement occurrence. For a reference edit, a volume gap beyond tolerance proves the shape changed. Otherwise the evaluator requires a conclusive shape difference. This handles a numerically inconclusive subtraction between nearly coincident inclined cuts in frames0018. Every predicted geometry match still requires the full comparison. All three models were rerun, and the previous model's original 548 outcomes were checked for changes. Native export covers selected examples and tests. All geometry routes share the OCCT kernel family.

## Run locally

Follow the [CPU setup](README.md) and [FreeCAD setup](FREECAD.md). Run from the project root with fresh output directories. Use `frame` for the transformer or `frame-cnn` for the matched control. Add the explicit coordinate check by selecting `frame-checked` or `frame-cnn-checked`. The historical automatic router and older checkpoints remain available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/frame/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode frame --output runs/review
```

Inspect the generated review.html, confirm directions, copy counts and links, then download reviewed.json. Each edit below starts from the original parameter values.

```sh
"$py" -m cadbench.cad_request export "$HOME/Downloads/reviewed.json" \
  --output runs/part --edit width=224 --edit f1_height=6 --edit f2_angle=-25 \
  --edit f2_tilt=22 --edit f3_x=9 --edit thickness=19
"$py" scripts/occt-audit.py runs/part --output runs/audit.json
```

## Reproduce the comparison

The [dataset guide](FRAME_DATA.md) describes the new splits. The project archive includes trained weights and measured results. Retraining replaces weights and training records, so use a separate copy to preserve the measurements.

```sh
"$py" -m cadbench.frame_eval --verify --output results/frame
"$py" -m cadbench.frame_eval --jobs 4 --output runs/comparison
"$py" -m cadbench.axis_eval --baseline runs/comparison --output runs/axis
"$py" scripts/frame-invariance.py
"$py" scripts/frame-data.py runs/data.zip
"$py" scripts/frame-report.py runs/report.html
"$py" scripts/frame-audit.py
make test
# Optional retraining of both variants
"$py" -m cadbench.frame --encoder cnn
"$py" -m cadbench.frame --encoder transformer
```

For a separate human evaluation, use the [voluntary study](FRAME_STUDY.md). Keep individual descriptions private and evaluate both frozen checkpoints on the same replies. No human results are included.
