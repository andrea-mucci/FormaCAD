# Gen-39 shared geometry and channel editing

[Gen-39 overview](GEN39.md) · [Previous shared model](SHARED38.md) · [Reviewed edits](VIEW38.md)

## What the model sees

The input is an aligned fluted part with oriented points, three axial depth images, a known box and a short channel edit. The frozen Gen-38 spatial model reconstructs a 32³ field. Gen-39 takes the first and last occupied horizontal sections at probability 0.5, averages material probability in four height bands and counts enclosed voids at each end. Counts use eight-connected empty pixels, discard exterior space and single pixels, and saturate at four. They describe openings in a prediction. They can disagree with physical topology, especially on thin walls and oblique parts.

A convolutional encoder and transformer produce 64 spatial tokens. They supervise both end sections and a channel-state classifier. Three attention queries send the same evidence to the language and recipe transformer. Its geometry tokens cannot attend to words. A checkpoint contains 1,319,181 parameters, of which 1,269,983 train. The field remains fixed throughout, which allows caching and preserves parent occupancy performance. The adaptive high-resolution experiment is separate. Its fine labels never enter the editor.

Real captures supervise sections only. Their axes have no guaranteed semantic meaning. Procedural captures additionally supervise channel counts, lobe count, nine continuous dimensions, edit intent and the resulting count or question. No human requests were added. The recipe decoder supports one to three ordered channels within a single family. Inspect the recovered dimensions, topology and edit before rebuilding.

## Controlled experiment

* Add 640 new training and 96 new evaluation shapes. Compare normalized mesh hashes with both previous joint datasets and check for duplicate fields within the available aligned manifests. Replay 384 earlier paired training shapes and retain the 192 earlier test shapes for regression. Generate noisy points and ideal registered depth views under the same protocol. The new split measures interpolation within that family.
* Start each arm from the matching Gen-38 shared field and view editor. The connected and disconnected fits share initialization, shuffled examples, words, optimizer, auxiliary targets and update count. The disconnected editor receives three learned constant tokens. Its spatial transformer still trains on sections and channel labels. This isolates the added geometry path beyond the original axial observations. An inference intervention cyclically shifts spatial evidence by one shape, which systematically changes channel count in the ordered split.
* Each of 600 AdamW steps uses 30 procedural rows, six per intent, plus 12 real capture conditions. Use cosine decay from 0.0015 on new layers and 0.000035 on the editor. Clip gradient norm at one. The objective combines intent and state cross entropy, half-weight lobe and auxiliary state losses, 14 times normalized dimension MSE, 0.4 times marginal result loss and binary section loss.
* Compare rebuilt volumes on a common 48³ cube. Inspect each generated recipe mesh and verify its expected Euler characteristic. Score raw edit proposals against source and result counts over 20 recurring test phrases. A separate review policy requests clarification whenever the predicted end counts disagree with the draft. It also rejects unknown words and infeasible actions. The direct count check always uses the original capture, including during the token swap. Geometry overlap, state accuracy and wrong proposals are paired by design. Bootstrap intervals average seeds first, then resample designs 5,000 times. They do not estimate variability across new training runs, language populations or object families.

## Reproduce privately

Use trusted local checkpoints and the private inputs from [Gen-38](SHARED38.md). Keep inventories, evidence, attribution, source data, caches, checkpoints, exports and real scores local. Set P to the previous milestone directory containing fusion, views, models, shared-data and the two shared runs. Set J to the earlier joint37 data directory. Set D to a fresh ignored directory under runs. For the additional compatible training release set B to its private batch directory and L to the last Gen-38 evaluation release. The intake command replays the training policy and checks prior exclusions. Without this release omit both the intake command and the extra argument and record the reduced training population.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
g=.venv-gpu/bin/python
"$p" -m cadbench.shared39_data --dataset "$P/fusion" --paired "$P/shared-data" \
  --views "$P/views" --joint "$J" --output "$D/data"
"$p" -m cadbench.shared39_intake --batch "$B" --dataset "$P/fusion" \
  --latest "$L" --output "$D/extra"
for n in 1 2; do
  parent="$P/shared-380$n/shared.pt"
  editor="$P/models/view-290$n.pt"
  "$g" -m cadbench.shared39_cache --dataset "$P/fusion" --paired "$P/shared-data" \
    --views "$P/views" --joint "$J" --new "$D/data" --extra "$D/extra" \
    --parent "$parent" --editor "$editor" --field "$P/fusion/study/380$n-topology.pt" \
    --output "$D/cache$n" --device cuda
  "$g" -m cadbench.shared39_train --cache "$D/cache$n" --parent "$parent" \
    --editor "$editor" --output "$D/study$n" --seed "390$n" --device cuda
  "$p" -m cadbench.shared39_eval --cache "$D/cache$n" --parent "$parent" \
    --study "$D/study$n" --output "$D/score$n.json"
done
"$p" -m cadbench.shared39_compare "$D/score1.json" "$D/score2.json" --output "$D/summary.json"
```

## Inspect a proposal

Use the registered observation archive described in [Gen-38](SHARED38.md). Preserve the original input separately. The draft observations describe the regenerated recipe. The section archive contains predicted end masks, and the field archive contains the unchanged parent probabilities. Both are advisory. Review the draft before supplying a confirmed count to the second command.

```sh
"$p" -m cadbench.shared39 --weights "$D/study1/connected.pt" --observations "$CAPTURE" \
  --instruction 'open every channel' --step --output "$D/draft"
cat "$D/draft/review.json"
# Only after reviewing the proposal
"$p" -m cadbench.revise38 "$D/draft" --confirm-through "$COUNT" --step --output "$D/edited"
```

## Optional later evaluation

For a subsequent evaluation-only release, replay its full exclusions and compare raw end slices with predicted sections. Use the six Gen-38 capture conditions per source. The metric averages binary material IoU across the first and last occupied planes. A learned map can improve this metric while moving or closing a small opening. Keep the scores private. These objects have no verified channel recipes or edit labels.

```sh
"$p" -m cadbench.shared39_external prepare --batch "$B" --output "$D/external"
"$g" -m cadbench.shared39_external score --cache "$D/external" --dataset "$P/fusion" \
  --paired "$P/shared-data" --new "$D/data" --extra "$D/extra" --device cuda \
  --weights "$D/study1/connected.pt" "$D/study1/control.pt" \
    "$D/study2/connected.pt" "$D/study2/control.pt" --output "$D/external.json"
```

## Procedural results and release decision

The table averages two fits per arm. The four local GPU fits took 201 seconds in total, excluding generation, source verification, frozen feature extraction and evaluation. Exact state requires both total and through counts. Volume overlap measures the editable recipe rebuilt from predicted dimensions.

| Editor | New 96 state | New 96 volume IoU | Earlier 192 state | Earlier 192 volume IoU |
|---|---:|---:|---:|---:|
| Gen-38 shared parent | 80.21% | 79.95% | 84.64% | 79.63% |
| Trained disconnected control | 84.38% | 79.95% | 86.72% | 79.92% |
| Gen-39 connected | **94.79%** | **80.60%** | **95.31%** | **80.05%** |
| Connected with swapped spatial evidence | 70.31% | 78.74% | 76.56% | 78.52% |

Direct counting on the frozen predictions recovered 87.50% and 91.15% of states respectively. The connected arm gained 10.42 percentage points in state accuracy over the trained control on new shapes. Its paired 95% bootstrap interval was +5.21 to +16.67 points. The corresponding volume gain was 0.65 points, with an interval of +0.07 to +1.22. On earlier shapes the volume interval spanned zero. The swap experiment shows dependence on spatial evidence. The experiment does not isolate the individual contributions of count features, section features and attention.

Each new design received 20 requests in each of two fits, yielding 3,840 decisions. All arms classified all 20 recurring intents correctly. This narrow vocabulary test provides little evidence about free-form language.

| Policy | Correct proposals | Wrong proposals | Warranted questions | Missed edits |
|---|---:|---:|---:|---:|
| Gen-38 raw | 1,496 | 432 | 1,736 | 176 |
| Disconnected raw | 1,592 | 352 | 1,768 | 128 |
| Connected raw | 1,840 | 112 | 1,840 | 48 |
| Connected with count check | 1,664 | 32 | 1,864 | 280 |

Use the connected model for **reviewed fluted drafts**. The count check reduces wrong proposals at a substantial cost in missed edits. Agreement can still be wrong because both predictions depend on the same field. A separate smoke edit rebuilt a three-channel draft, opened the remaining blind channel and reopened both STEP solids with the expected tunnel counts.

Keep raw field sections as the geometric reference for inspection. Even on the new procedural shapes the auxiliary masks averaged 93.14% section IoU against 95.95% for the raw slices. The learned section decoder is experimental. Future work should test a count-only learned control, collect independent wording and partial scans, and evaluate whether adaptive field evidence improves editable recovery on new families.
