# Gen-24 shared transformer

One checkpoint now predicts upright loft parameters, short opening edits and a sequence of section counts. These tasks share the same two attention layers. Each task has its own input or output projections. The loft and language passes retain the [Gen-22 interface](UNIFIED22.md). A separate pass through the shared encoder reads the section observations. The model has 117,936 trainable parameters per fit. Optional contour correction adds 1,506 parameters.

## Generate a part locally

Use the project Python environment, a trusted local checkpoint and a registered observation file with outward normals, points, depth maps, masks, center and pitch. Use a fresh destination. The example writes a loft proposal and the estimated source section counts.

```sh
umask 077
python -m cadbench.unified24 runs/input.npz \
  --weights runs/shared24/model.pt --output runs/loft24
```

An optional `--instruction runs/edit.txt` requests an opening edit. Review the decision before using any output. The short command requires a successful upright loft reconstruction and the section estimates describe the original part. For branching shapes, use the Gen-24 section generator. The combined pipeline accepts `--shared24` and keeps section and loft candidates separate.

In Python, load the model with `cadbench.unified24.load`. Use `predict_registered(model, arrays)` for the earlier observation format or `predict(model, triangles)` to simulate denser measurements on a screened mesh. Both return eight pairs ordered from bottom to top. Each pair gives the numbers of separate regions and internal holes, with three meaning at least three. Matching all pairs still leaves contour dimensions and connectivity between planes uncertain.

## How the model generates topology

The [Gen-23 observation methods](TOPOLOGY23.md) estimate occupancy from oriented samples and from depth images. Descriptors from eight heights and two modalities form sixteen tokens. Attention sees all available observations. Modality masking removes missing tokens before attention and pooling.

A recurrent decoder generates one pair at a time. Its input includes the pooled encoding at this height and an embedding of the preceding pair. A learned start symbol initializes the sequence. Separate four-class heads estimate region and hole counts. A fixed logit bonus of 1.5 favors the direct counts from the point mask, or the view mask when points are hidden. The model can override that preference. At inference it feeds back its own highest-scoring pair. No reference counts enter inference.

These counts constrain the downstream choice of measured contours. The network does not directly predict spline control points, an arbitrary feature tree or printability. Inspect the CAD checks and any differences between predicted and reconstructed sections.

## Reproduce training and evaluation

First prepare the three synthetic [Gen-22 parent checkpoints](UNIFIED22.md), the [Gen-23 primary baseline](TOPOLOGY23.md) and the [contour corrector](CORRECT22.md). Adjust paths to their local directories. Run from the repository root. The commands use fresh local outputs. Keep generated arrays and fitted weights private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.unified24_data --output runs/sections24
python -m cadbench.unified24_train --data runs/sections24 --output runs/shared24 \
  --parents runs/unified/model.pt runs/unified/seed-2202.pt runs/unified/seed-2203.pt
python -m cadbench.unified24_eval --data runs/sections24 \
  --weights runs/shared24/model.pt runs/shared24/seed-2402.pt runs/shared24/seed-2403.pt \
  --parents runs/unified/model.pt runs/unified/seed-2202.pt runs/unified/seed-2203.pt \
  --previous runs/topology/model.pt --correction runs/correction/model.pt \
  --output runs/shared24/summary.json
```

The generator reuses 400 original training shapes and adds 420 compositions with bores in forks, handles and three-prong forms. The combined training set has 820 designs. An occupancy digest check rejects exact grid repeats across the generated splits. Related templates can still occur across splits. Targets come from the implicit solid sampled on a finer grid. The decoder sees reference history at randomly selected preceding steps during training only.

Each of 800 updates combines 32 topology examples with 16 examples drawn from the earlier 540 synthetic lofts and project-written instructions. The shared encoder receives gradients from both tasks. Rehearsal combines supervised loft and edit losses with a penalty on changes from the frozen parent's outputs. AdamW starts at 0.00005 for inherited parameters and 0.002 for new ones, with cosine decay and gradient clipping. Training can reuse a trusted tensor cache from `geometry21_train.dataset(540)` through `--cache`. The first fit is primary. Two repeats use different parent weights and random seeds.

## Interpretation

The familiar and shifted tests reuse the two Gen-23 suites. The shifted suite motivated the additional training families, so it is a development comparison. The new test changes branch offsets, staggers bore floors and uses flatter handle spans with blind openings. It still shares the synthetic representation. All tests score complete profiles only when every pair matches.

| Exact profiles out of 150 | Direct point counts | Gen-23 | Gen-24 primary |
| --- | ---: | ---: | ---: |
| Familiar | 116 | 136 | 133 |
| Earlier shift | 108 | 82 | 129 |
| New combinations | 102 | 25 | 72 |

The primary fit recovered 54 of the 60 bored forks and handles on the earlier shift, up from zero. Direct point counts still performed better on the new combinations. Training data, initialization and architecture all changed together. The comparison cannot isolate the effect of sharing attention. The [synthetic report](results/gen24/unified.json) includes per-family results, repeated fits and inference checks that remove the count bonus or previous-pair feedback without retraining.

The loft regression uses the harder 60-design Gen-22 suite with a raw fallback. It measures material overlap on triangulated recipes at resolution 64 and counts failures as zero. The correction comparison uses the same frozen corrector on each generator. The language regression crosses the same 60 known before recipes with 20 synthetic instructions. Agreement requires all three guarded decisions to support the same edit. The resulting 1,200 trials share examples and do not measure new human writers.

Removing the direct count bonus reduced exact matches on new combinations from 72 to 22. Replacing previous-pair feedback with the start symbol at every height raised them to 102, while lowering familiar matches from 133 to 126. The recurrent hidden state still carries earlier observations in this check. These are diagnostics on fixed weights. Test a learned choice between history and direct measurements on fresh combinations before changing the default.

Both primary generators recovered all 60 loft operation types. Mean overlap moved from 94.13% to 94.19% before correction and from 95.97% to 96.01% after correction. These small differences support retaining loft behavior. They provide little evidence of improved dimensional accuracy.

Across three fits, exact profiles ranged from 132 to 133 on familiar designs, 128 to 130 on the earlier shift and 46 to 75 on the new combinations. That last range makes the primary score alone an unreliable guide to transfer.

The primary Gen-24 editor made 212 correct and 60 incorrect proposals, compared with 215 and 65 for its parent. Requiring three-model agreement yielded 184 correct proposals, zero incorrect proposals and 1,016 questions. The parent ensemble proposed two more correct edits on this same suite. Keep human review and collect independent wording before changing the clarification policy.
