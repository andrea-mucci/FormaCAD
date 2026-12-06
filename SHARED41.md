# Continued multimodal training

[Overview](GEN41.md) · [Gen-40 parents](SHARED40.md) · [Separate feedback experiment](FEEDBACK41.md)

The earlier width study found little benefit above 6.09M on this task. Continue the two independently fitted large Gen-40 checkpoints, preserving the model interface, attention mask and frozen spatial field. The language and recipe heads remain trainable. Section supervision on real geometry has no editable recipe or human instruction labels.

## Matched studies

* **Parent** measures each original checkpoint again.
* **Control** continues fitting with 256 additional procedural examples and the earlier real training pool.
* **Expanded** adds eligible real section examples. The total update count and real examples per batch remain fixed, so historical examples are sampled less often.
* **Metric** uses the expanded pool and adds a differentiable loss in millimetres. Compare metric with expanded to estimate the effect of the additional supervision.

At five normalized heights, evaluate the analytic outer profile at 48 angles. Decode the continuous outputs into physical dimensions. Include height, top opening widths, observable floor elevation and top opening centers. Use the labelled channel state and lobe count for both sides of this training loss. Discrete predictions retain their original classification losses. Suppress the floor term when all channels go through and zero unused center slots. Add 0.08 times the sum of two mean smooth L1 losses, one over profile coordinates and one over dimensions. This is a training approximation. Actual export and inspection remain independent.

Use 300 AdamW updates per continuation, 30 generated requests and 12 real section examples per step. Retain the Gen-40 learning rates and cosine schedule. Within each parent, match the procedural ordering and language draws. Compare the three arms with the same parent on 64 new shapes and 20 recurring requests per shape. The same generator family appears in training. Evaluate real end sections separately across six capture conditions per design. Check raw field sections as a baseline. Do not infer real edit accuracy from section overlap.

The comparison averages the paired seeds first and bootstraps whole procedural designs. Errors and missed edits are counts per design across twenty requests. The intervals do not include uncertainty over new families or authors. The dataset comparison measures one particular change in sampling mixture.

## Private reproduction

Use the local roots described in the [parent study](SHARED40.md). Set P to the Gen-38 experiment, J to the joint37 dataset, B to the Gen-39 shared root, A to the Gen-40 shared root, R to the new reviewed release batch, and D to a fresh private destination. Verify rights, exclusion history and label provenance before training. Preserve each batch's training and evaluation roots, policies, notices and ordered indexes. The loader checks prior index coverage, rejects incompatible training licenses and excludes repeated training rasters. It reuses trusted local replay manifests when available. The final split validation also checks normalized identities and aligned grid duplicates.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g=.venv-gpu/bin/python
"$g" -m cadbench.shared41 build --output "$D/data"
for n in 1 2; do
  parent="$A/study$n/large.pt"
  common=(--old "$B/cache$n" --previous "$A/cache$n" --parent "$parent" --device cuda)
  "$g" -m cadbench.shared41 prepare "${common[@]}" \
    --dataset "$P/fusion" --paired "$P/shared-data" --views "$P/views" --joint "$J" \
    --earlier "$B/data" --extra "$B/extra" --external "$B/external" \
    --prior "$A/data" --new "$D/data" --batch "$R" --output "$D/cache$n"
  "$g" -m cadbench.shared41 train "${common[@]}" --cache "$D/cache$n" \
    --seed "410$n" --steps 300 --output "$D/study$n"
  "$g" -m cadbench.shared41_eval score --cache "$D/cache$n" --parent "$parent" \
    --study "$D/study$n" --device cuda --workers 2 --output "$D/score$n.json"
done
"$g" -m cadbench.shared41_eval compare "$D/score1.json" "$D/score2.json" --output "$D/summary.json"
```

Use the existing shared40 or review40 commands with the selected private checkpoint for inference. The separate feedback41 correction network checks its original editor hash. Regenerate drafts and refit that correction before pairing it with a different editor.

## Inspect native exports

Run this inside the loop after training each seed. It takes the first twelve fresh designs in manifest order, reconstructs each pre-edit recipe with all four models and measures the reopened smooth STEP against the generating solid. Failed builds remain in the denominator. The inspection covers the [Gen-40 dimensions](PRECISION40.md). A correct count of openings alone is insufficient.

```bash
"$g" -m cadbench.shared41_step --cache "$D/cache$n" --parent "$parent" \
  --study "$D/study$n" --output "$D/step$n" --workers 2
```

## Synthetic results

Two independent parent checkpoints, 64 held-out designs and 20 recurring requests per design gave the following averages. IoU measures volumetric overlap on the 48³ grid. Lower dimension errors are better.

| Method | IoU | Radius MAE (mm) | Height MAE (mm) | Channel state |
|---|---:|---:|---:|---:|
| Gen-40 parent | 0.81163 | 1.418 | 3.237 | 96.875% |
| Continued control | 0.81732 | 1.357 | 3.083 | 96.875% |
| Expanded sections | 0.81714 | 1.357 | 3.083 | 96.875% |
| Expanded with metric loss | 0.82150 | 1.363 | 2.957 | 96.875% |

Relative to expanded training alone, the metric loss improved overlap by 0.44 percentage points (paired 95% interval +0.07 to +0.84). The corresponding height and radius intervals both include zero. The change in section sampling alone showed no clear improvement in synthetic overlap. Each arm averaged 28 wrong guarded decisions and 40 missed guarded edits per 1,280 requests.

All 96 reopened pre-edit STEP drafts across two seeds and four arms had the expected measured layout on the same twelve designs. None met every selected nominal dimension even at ±0.50 mm. Keep the metric variant experimental. Continue to use independent drawing checks and compare both numerical fitting initializations. Do not substitute these checkpoints into the separately calibrated correction pipeline.
