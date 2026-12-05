# FormaCAD Gen-22

Gen-22 shares one transformer between upright loft reconstruction and short edit decisions. A separate learned corrector moves section vertices. The existing CAD kernel builds the solids and reopens STEP. This remains an experimental system for a bounded family of shapes.

- [Unified model, language tests and editable replay](UNIFIED22.md)
- [Learned contour correction](CORRECT22.md)
- [Private source screening](INTAKE22.md)
- [Earlier generation and quality estimator](GEN21.md)

The unified model has 100,380 trainable parameters. The correction network adds 1,506. The overlap estimator is a separate regression. Training starts from random weights, with three independent initializations on the same synthetic training set. The first seed is the primary comparison throughout. Separate adaptation uses reviewed real surfaces.

## Try the combined workflow

Use the project Python environment and the Gen-21 observation format. Supply registered outward normals and three depth maps with point samples. Keep files in ignored local storage. The example assumes existing local checkpoints and a fresh destination.

```bash
umask 077
python -m cadbench.pipeline22 runs/source.npz \
  --unified runs/unified/model.pt --correction runs/correction/model.pt \
  --quality runs/quality/quality.json --output runs/reconstruction \
  --instruction runs/request.txt --native
```

Omit the instruction for reconstruction alone. The generator first tries contour refinement. If that fails validation, it tries its unrefined prediction and records the fallback. The learned corrector receives only the observations and proposed recipe. It can adjust existing rings but cannot add a missing opening or change a floor elevation.

Both alternatives undergo CAD checks. The frozen Gen-21 estimator ranks surviving candidates from measured surface discrepancies. It has not been recalibrated for Gen-22. Its 0.65 review threshold is experimental. A decision to ask defers editing. Diagnostic candidate folders may exist even then. Inspect decision.json before using anything.

On acceptance, recipe.json describes the reconstructed source. With an instruction, the edit has its own decision and, if accepted, its own output under edit/. Use `--opening-scale` only when specifying the radial fraction for a new opening. The edited shape deliberately differs from the source, so the reconstruction score cannot certify it. Review dimensions, wall thickness and topology before printing.

## Reproduce the comparison

Train the generators and corrector as described in their guides. Reuse the frozen compact Gen-21 checkpoint and its quality model. Run from the repository root.

```bash
python -m cadbench.benchmark22 --baseline runs/geometry/model.pt \
  --unified runs/unified/model.pt runs/unified/seed-2202.pt runs/unified/seed-2203.pt \
  --correction runs/correction/model.pt --output runs/synthetic22
# Repeat with --legacy and a fresh output for the earlier suite.

python -m cadbench.transfer22 --root runs/external/release \
  --baseline runs/geometry/model.pt --output runs/baseline22
python -m cadbench.transfer22 --root runs/external/release \
  --unified runs/unified/model.pt --correction runs/correction/model.pt \
  --quality runs/quality/quality.json --reference runs/baseline22/summary.json \
  --output runs/transfer22
```

The synthetic benchmark scores triangulated recipes at scanline resolution 64. Compare raw, refined, fallback-enabled unified and corrected results separately. Point-only and view-only runs omit the fallback. Each paired interval resamples whole designs. Variation across seeds measures a different source of uncertainty.

Transfer uses the same 24 distinct projects and families as Gen-21, with reopened STEP and resolution 96. Rejected predictions score zero. The ranked score covers every input. The proposed subset excludes questions. Inspect coverage before interpreting its mean. Real evaluation uses the first seed. Repeated use of these benchmarks makes a fresh independent evaluation important.

Transfer stores a private manifest and one record per completed case. Resume an interrupted run with identical inputs and software. Use a fresh directory after code or dependency changes. One worker is the default. Detailed CAD operations can consume several gigabytes per worker.

## Adapt the shared encoder on private surfaces

```bash
python -m cadbench.adapt22 --weights runs/unified/model.pt \
  --prior runs/thingi-batch --extra runs/commons-batch \
  --external runs/external/release --output runs/adapted
```

Each batch needs its reviewed release/ and train/ directories. The command checks their manifests and protected evaluation indexes. Preserve all local attribution and consent records. Keep adapted weights and real results private.

Only the shared attention encoder changes. The model learns to match point samples to depth views of the same object in both directions. Each modality is normalized separately. Synthetic rehearsal penalizes drift in geometry and language predictions relative to the frozen parent. No CAD history or edit labels are inferred from repository metadata.

The command saves weights before measuring retrieval on the fixed external gallery. Ties receive the worst matching rank. Rerun geometry and language evaluations on the adapted checkpoint to check for regressions. Matching two observations of an object does not establish that the recovered CAD is editable or dimensionally accurate.

## Results and interpretation

| Synthetic suite | Gen-21 compact | Shared model after refinement | With fallback | With learned correction |
| --- | ---: | ---: | ---: | ---: |
| Earlier 60 designs | 93.36% | 93.35% | 93.35% | 96.94% |
| Harder 60 designs | 90.30% | 90.21% | 94.13% | 95.97% |

These are mean material overlaps for the primary seed. On the harder suite, retaining the original network proposal rescued three invalid refinements. Learned correction improved the mean further. Corrected means ranged from 95.87% to 96.07% across the three fits. The shared architecture alone did not improve reconstruction. See the [paired measurements](results/gen22/geometry.json) for failures, subsets and uncertainty.

For edit requests, optionally add `--agree runs/unified/seed-2202.pt runs/unified/seed-2203.pt`. Only the primary model reconstructs the source. The others can withhold an edit when the proposed targets differ. These models share training examples and can make the same mistake. Review even unanimous proposals.

## Keep the compact generator available

For unfamiliar real surfaces, add `--fallback runs/geometry/model.pt` to the combined workflow. This must be the compact checkpoint used to fit the quality estimator. It adds a third candidate even when unified generation fails. All candidates are ranked on the same observed surface errors before any requested edit. This costs an additional reconstruction and STEP check.

This option was introduced after inspecting the real transfer benchmark. Treat any improvement on that benchmark as exploratory. To reproduce the exploratory comparison without rebuilding earlier solids, use the saved Gen-21 residuals and the Gen-22 transfer report including its rerun baseline.

```bash
python -m cadbench.fallback22 --current runs/transfer22/summary.json \
  --previous runs/transfer/summary.json --quality runs/quality/quality.json \
  --output runs/compact-comparison.json
```

The replay checks identities, weights and agreement of the two compact measurements. Source overlap labels are used only for evaluation. Retain an independent project and writer split for the next decision about defaults.
