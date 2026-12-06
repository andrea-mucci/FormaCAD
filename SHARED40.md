# Gen-40 shared transformer

[Gen-40 overview](GEN40.md) · [Parent architecture](SHARED39.md)

## What scales

Both variants continue the connected Gen-39 model. They use oriented points, three registered depth cameras, a known bounding box and a short edit request. The joint transformer predicts an editable fluted recipe, the current channel state and a requested change or question. Its geometry tokens cannot attend to words, so the same capture produces the same starting design across requests. The separate 49,198-parameter spatial field stays frozen. Fine reconstruction is a separate check in the review workflow.

| Variant | Blocks | Width | Heads | Total parameters | Trainable |
|---|---:|---:|---:|---:|---:|
| Compact | 5 | 192 | 4 | 1,616,205 | 1,567,007 |
| Large | 5 | 384 | 8 | 6,093,261 | 6,044,063 |

The additional block starts as an identity by zeroing its two residual outputs. In the large variant, each original head and hidden unit is copied twice. The outgoing weights divide their contributions equally. This preserves the starting editor function to floating point precision in evaluation mode. Dropout and the new block allow copies to diverge during training. Both variants learn all editor and section parameters. Neither uses a third-party language model.

## Topology and training

The section decoder starts from the field's bottom and top material logits with probabilities clipped to [0.015, 0.985]. It learns residual corrections. In addition to the Gen-39 losses, a local Euler loss compares predicted and target material connectivity in overlapping 8 × 8 windows at stride four. For binary masks, summing the pixel contributions over the whole plane gives occupied pixels minus adjacent occupied pairs plus filled 2 × 2 squares. For probabilities, the products approximate independent occupancy. The loss uses smooth L1 with weight 0.25. It can miss cancelling errors and cannot certify a 3D tunnel.

The training set adds 512 procedural shapes to 1,024 pairs. Real captures contribute section supervision only, with six capture conditions per eligible shape. No new human text enters the study. The new 128-shape test set uses the same generator and 20 recurring test phrases. This measures generalization to unseen shapes within one family. The older 96 shapes remain a regression set. The pipeline checks normalized mesh and aligned raster overlap across available manifests, checks earlier joint mesh exclusions, and keeps evaluation sources out of training.

Two parent seeds each initialize a compact and a large fit. Both fits see matching shuffled examples and words for 500 AdamW updates. Each step uses 30 procedural requests, balanced by intent, plus 12 real captures. Cosine learning rates start at 0.000025 for the editor and 0.0006 for the section network. Gradient norm is clipped at one. This compares width at equal updates. The larger model consumes more compute. Comparison against Gen-39 also includes new data, extra depth, further training and the changed section objective.

Evaluation rebuilds each recipe mesh, verifies its expected Euler characteristic and measures material IoU at 48³. Exact state requires both channel count and through count. The optional section guard asks whenever the original field counts disagree with the draft. Wrong proposals count incorrect source states even when the resulting count happens to match. Review remains mandatory. A cyclic shift of field evidence probes reliance on that modality. Bootstrap intervals average seeds first and resample designs 5,000 times. They describe uncertainty over these designs only.

On real captures, report end-mask IoU and simultaneous agreement of both section opening counts with raster targets. Ignore one-pixel voids and use eight-connected empty pixels. A correct count may hide misplaced holes. Learned sections remain advisory. There are no real recipe or edit labels in this experiment.

## Procedural results

Both seeds completed 500 updates per arm. Each design receives the same 20 requests. Wrong proposal totals include both seeds. The guard column counts wrong proposals after requiring agreement with the original field's end counts.

| Designs | Model | Exact channel state | Recipe IoU at 48³ | Wrong | Wrong with guard |
|---|---|---:|---:|---:|---:|
| 128 new | Gen-39 parent | 96.88% | 79.20% | 96 | 16 |
| 128 new | Compact | 97.66% | 79.78% | 64 | 16 |
| 128 new | Large | 97.66% | 79.98% | 64 | 16 |
| 96 previous | Gen-39 parent | 94.79% | 80.60% | 112 | 32 |
| 96 previous | Compact | 94.79% | 80.97% | 120 | 48 |
| 96 previous | Large | 94.79% | 81.32% | 120 | 48 |

On new designs the large model gained 0.78 percentage points of IoU over the parent, with a paired 95% interval of +0.41 to +1.16. Its gain over compact was 0.20 points, with an interval of −0.05 to +0.44. The width advantage remains uncertain. Swapping the large model's spatial evidence reduced exact state to 79.30%. The guard reduced wrong proposals on the new designs while raising missed edits from 32 to 312 across 5,120 requests. Older guarded errors increased relative to Gen-39. Keep review in place.

## Private reproduction

Use trusted local inputs from [Gen-39](SHARED39.md). Set `P` to the Gen-38 experiment root, `J` to the joint37 data directory, `B` to the Gen-39 shared directory including the external evaluation cache, `R` to the new private release batch, and `D` to a fresh ignored output directory. Keep evidence, attribution, inventories, observations, identifiers, checkpoints, detailed scores and drafts local.

The batch needs evaluation and training releases, their ordered exclusion lists and policies. The training history must include the new evaluation release. The loader checks compatible CC BY-SA 4.0 training records and drops repeated training rasters. It can reuse trusted local Gen-39-format provenance replay manifests after checking the ordered indexes, policy, credits and row identities. Without those manifests it runs full intake verification. It recomputes normalized geometry during capture preparation.

```sh
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g=.venv-gpu/bin/python
"$g" -m cadbench.shared40_data build --output "$D/data"
for n in 1 2; do
  "$g" -m cadbench.shared40_data prepare --dataset "$P/fusion" \
    --paired "$P/shared-data" --views "$P/views" --joint "$J" \
    --earlier "$B/data" --extra "$B/extra" --external "$B/external" \
    --old "$B/cache$n" --batch "$R" --parent "$P/shared-380$n/shared.pt" \
    --new "$D/data" --output "$D/cache$n" --device cuda
  "$g" -m cadbench.shared40_train --old "$B/cache$n" --cache "$D/cache$n" \
    --parent "$B/study$n/connected.pt" --output "$D/study$n" --seed "400$n" --device cuda
  "$g" -m cadbench.shared40_eval score --old "$B/cache$n" --cache "$D/cache$n" \
    --parent "$B/study$n/connected.pt" --study "$D/study$n" \
    --output "$D/score$n.json" --device cuda
done
"$g" -m cadbench.shared40_eval compare "$D/score1.json" "$D/score2.json" --output "$D/summary.json"
```

For an aligned fluted capture, preserve the original observations separately. Review dimensions and openings before explicitly confirming a proposed count. Unknown words, count conflicts and infeasible edits require clarification. The standalone draft does not run the separate high-resolution comparison.

```sh
"$g" -m cadbench.shared40 --weights "$D/study1/large.pt" --observations "$CAPTURE" \
  --instruction 'open every channel' --step --output "$D/draft"
cat "$D/draft/review.json"
# Only after reviewing the draft and proposal
"$g" -m cadbench.revise38 "$D/draft" --confirm-through "$COUNT" --step --output "$D/edited"
```

## Optional larger width experiment

The same five-block architecture accepts integer expansion factors from 3 through 16. Width is 192 times the factor and each head still has 48 channels. The factor scales each packed Q, K and V block independently. Test coverage checks preserved starting predictions at factors one, two and three. The larger experiment uses fused AdamW on CUDA and scales the starting editor rate by 2 divided by the width factor. Measure peak memory on the target GPU before committing to a full schedule. Equal update counts still have different compute costs.

Use the same matched cache and parent as the corresponding compact run. Set `F` to a feasible width factor, `N` to the update count and `n` to the parent seed suffix. Keep each study in a new output directory. The two-arm compare command above is specific to compact and large. Compare an optional wider result against the corresponding seed, and report any difference in update count.

```sh
"$g" -m cadbench.shared40_train --old "$B/cache$n" --cache "$D/cache$n" \
  --parent "$B/study$n/connected.pt" --output "$D/width-$F-$n" \
  --seed "400$n" --steps "$N" --wide-factor "$F" --device cuda
"$g" -m cadbench.shared40_eval score --old "$B/cache$n" --cache "$D/cache$n" \
  --parent "$B/study$n/connected.pt" --study "$D/width-$F-$n" \
  --output "$D/width-$F-$n.json" --wide-factor "$F" --device cuda
```
