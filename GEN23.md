# FormaCAD Gen-23

Gen-23 adds a second way to reconstruct a complete mesh and a small transformer that estimates how many regions and holes appear at different heights. These solve different tasks. The CAD builder traces measured contours. The predictor can flag sections for inspection when only sampled observations are available.

- [Reconstruct and edit changing sections](SECTIONS23.md)
- [Train the section predictor](TOPOLOGY23.md)
- [Expand a reviewed training release](INTAKE23.md)
- [Existing language, loft and correction workflow](GEN22.md)

## Try the four examples

Use the project Python environment from the repository root. The demo needs no checkpoint. Open the resulting HTML locally to rotate the original and recovered parts together.

```sh
umask 077
python -m cadbench.demo23 --output runs/demo23 --html runs/demo23/examples.html
python -m cadbench.recovery23 runs/demo23/handle.obj --output runs/handle23
```

Recovery attempts the earlier upright contour loft and eight stacked sketches. It reopens each STEP, restores source coordinates for measurement and checks the number of independent tunnels. A proposal needs the same tunnel count as the source and at least 65% estimated material intersection over union. The higher overlap wins, with ties going to the loft. A decision to ask leaves any intermediate files for diagnosis only. Read decision.json before using a candidate. The loft STEP uses its recipe's local frame. Layered STEP uses the input frame.

Selection uses a 64 by 64 scanline grid. The benchmark measures the frozen choice again at 96 by 96. Both grids see the complete source. Small details can escape both. Matching tunnel counts cannot verify the location of a hole or the survival of an open branch. Inspect dimensions, wall thickness and connectivity before printing.

| Constructed example | Selected representation | Audited material overlap |
| --- | --- | ---: |
| Loop handle | Layers | 87.91% |
| Branching cradle | Layers | 96.51% |
| Three wells | Layers | 99.66% |
| Leaning cup | Loft | 98.99% |

These four demonstrations average 95.77%. They illustrate supported operations. They cannot estimate performance on unfamiliar projects. See the [measurements](results/gen23/demo.json).

## Inspect a neural proposal

The Gen-22 generator retains its 100,380 parameters. Its optional learned correction has 1,506. The new 39,800-parameter section transformer trains separately from scratch. Enabling all three uses 141,686 neural parameters for one seed, excluding the quality regression and optional additional models.

Pass `--topology runs/topology/model.pt` to the [Gen-22 pipeline](GEN22.md). The adapter estimates axis extents from registered samples and depth extrema, transforms normals and resamples the views. It compares predicted counts with the candidate loft at eight equally spaced midpoint heights. The decision records zero-based indices of disagreements. This advice concerns the source before editing. It never overrides the CAD checks or changes an edit decision. The mesh command also accepts `--weights` to simulate denser observations and highlight complex sections.

The primary predictor matched all eight pairs on 136 of 150 familiar synthetic designs and 82 of 150 shifted designs. Direct counting on the point-derived masks matched 108 shifted designs. Keep the simpler comparisons and review difficult cases. A larger network should wait until combined features generalize more reliably.

## Evaluate a protected release locally

Use a reviewed, evaluation-only release with one mesh per project. Keep it out of fitting, tuning and checkpoint selection. Record the test population and policy before scoring. Use fresh output directories. The first command compares full-mesh recovery. The second scores predictions against rasterized sections, including single modalities, direct counts, a training prior and the registered Gen-22 input format.

```sh
python -m cadbench.benchmark23 --root runs/held-out --output runs/full23
python -m cadbench.benchmark23 --root runs/held-out --output runs/profiles23 \
  --weights runs/topology/model.pt
```

Report coverage alongside conditional overlap. The all-project mean assigns zero to failures and deferred decisions. Individual method scores include valid shapes even when their tunnel counts differ. Only the selected column applies the policy. Profile sections from a single design are correlated.

For a separate private adaptation experiment, supply the reviewed Thingi training batch and the expanded Commons batch. The command checks training permissions, source identities, normalized geometry and approximate similarity against the evaluation exclusions. Keep the attribution records. Human review remains necessary for related designs, aliases and rights.

```sh
python -m cadbench.adapt23 --weights runs/topology/model.pt \
  --prior runs/thingi-batch --extra runs/commons-batch \
  --external runs/held-out --output runs/adapted23
```

This experiment trains for 80 more steps using 16 real observations and 16 synthetic examples per batch. Each training mesh supplies two observation formats and eight measured count pairs. Rehearsal samples the first 80 synthetic training designs. The training prior stays fixed. Repeat the profile benchmark with the final private weights in a new directory. Use a fresh project split for future decisions.

## Collect independent wording

```sh
python -m cadbench.writers23 --kit --output runs/independent.html
python -m cadbench.writers23 --responses runs/answers.json \
  --training runs/reviewed-training.jsonl \
  --weights runs/unified/model.pt runs/unified/seed-2202.pt runs/unified/seed-2203.pt \
  --output runs/writer-scores.json
```

Give the blank offline form to someone who has never supplied training text. Keep the six answers together. Supply all relevant training exclusions as JSONL with split, author and text fields. The scorer checks consent, pair identity, aliases and exact wording after case and whitespace normalization. Verify identity separation and meaning manually before scoring. If the whole submission passes, repeat with the printed review digest. Keep rejected batches separate and record exclusions. Never rewrite a test answer to improve a score.

The report compares the first model with agreement across models on known before recipes. The six changes cover opening edits only. Independent writers and broader conversation tasks are still needed. Keep submissions, per-project measurements, source assets, attribution records and fitted weights in private storage.
