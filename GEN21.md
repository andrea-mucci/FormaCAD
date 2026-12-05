# FormaCAD Gen-21

Gen-21 reconstructs upright section lofts, compares candidate solids with observed surfaces and routes short edit requests. It uses separate networks trained from scratch. The largest generator has 1,014,307 trainable parameters, about 1.01% of the proposed 100 million. The compact generator has 72,531. Both use the same training budget of 600 updates on 540 synthetic sources. Compare them on the same inputs before choosing a checkpoint.

| Task | Trainable parameters | Guide |
| --- | ---: | --- |
| Generate an editable loft | 72,531 or 1,014,307 | [Geometry and synthetic benchmarks](GEOMETRY21.md) |
| Select an edit or ask a question | 98,692 | [Private language training](LANGUAGE21.md) |
| Retrieve across points, views and shape labels | 45,464 | [Source preparation](THINGI.md) |
| Predict Boolean operations given ordered primitives | 18,498 | [Earlier system](GEN20.md) |

The quality estimator adds a small regression over nine measured discrepancies. These counts describe separate tasks and alternative checkpoints. There is no single language model with their combined parameter count.

## Choose the reconstruction path

Start with the compact generator. On 60 new synthetic designs, mean material overlap after refinement was 90.30% for compact and 90.29% for large. The two checkpoints rejected the same three designs. The largest improvement came from fitting contours to observations. Keep the larger checkpoint for experiments across more training seeds and shape families.

With an original mesh, use [measured recovery](RECOVER21.md). It compares reopened solids with the original material. Keep that result separate from generation using bounded observations. With registered samples and depth views, use the candidate selector below. For a single modality, use the geometry CLI directly. For editing, pass a proposed recipe to the language tool and review the requested dimensions before exporting.

The supported geometry is limited to section lofts. Fine relief, handles, branches, overhangs that change topology and arbitrary feature histories remain difficult. A valid STEP file can still miss an opening or change a wall. Inspect sections and critical dimensions before printing.

## Reproduce the quality experiment

Use the project CAD and Torch environment. Keep all real observations, answers, weights and per-object reports in ignored local storage. Prepare a reviewed training release and protect the external evaluation index following [the intake guide](THINGI.md). The paths below stand for your own releases and checkpoints. Use fresh output directories.

```bash
models=(--small runs/small.pt --large runs/large.pt --previous runs/gen20.pt)
python -m cadbench.quality21_eval "${models[@]}" --root runs/intake/release \
  --fit runs/intake/train --cache runs/cache21 --output runs/quality
python -m cadbench.quality21_eval "${models[@]}" --root runs/external/release \
  --quality runs/quality/quality.json --cache runs/cache21 --output runs/transfer
python -m cadbench.quality21 "${models[@]}" runs/observation.npz \
  --quality runs/quality/quality.json --output runs/decision
```

The observation NPZ uses the organic mesh target convention with registered millimetre points, unit normals, three 64 by 64 depth maps, masks, center and pitch. The selector needs the same checkpoint hashes used at fit time. Omit optional large or previous weights consistently across all three commands. Use a fresh cache after changing dependencies or observation preprocessing.

Each viable recipe passes STEP export and reopening. The estimator compares distances in both directions, normal agreement, silhouettes, depth and extent. It fits nonnegative penalties on standardized log errors with equal total weight per project. The target is material intersection over union (IoU) measured by scanlines at resolution 96. Only the offline evaluator sees this target. Training diagnostics hold out connected groups together. Transfer uses the earlier fixed hash selection of 24 evaluation assets.

The default cutoff of 0.65 is experimental. Below it, the tool requests better input and writes only a decision. Above it, the selected solid still requires review. Add `--native` for FreeCAD export. Compare **selected** over every input (failures score zero) with **proposed** over just the accepted subset. Always report the denominator. A high estimated overlap does not guarantee a printable part.

## Retrain retrieval independently

```bash
python -m cadbench.retrieval21 --cache runs/base-cache --extra runs/intake/train --output runs/retriever
python -m cadbench.unified19_external --cache runs/base-cache --model runs/retriever \
  --release runs/external/release --output runs/gallery-evaluation.json
```

Use the original Gen-19 cache, comparator and split. The extra batch contributes only screened training observations with synthetic shape descriptions. The evaluation output retains the historical gen19 metric names for the newly fitted shared encoder. Compare identical gallery IDs in both directions. Keep evaluation-only material out of every fit, including calibration. Measure unseen writers and unseen shape families before increasing model size again.

## Compare checkpoints on the same inputs

```bash
python -m cadbench.compare21 runs/transfer/summary.json --output runs/comparison.json \
  --small runs/small.pt --large runs/large.pt
```

The same command accepts synthetic rows.json. It resamples whole paired designs 10,000 times with seed 21 and reports a percentile interval for the mean difference. Positive values favor the second model. One fit per architecture cannot measure variation across training seeds. Transfer expects distinct projects. Related shapes or creators can still make the interval optimistic.

Supplying both checkpoints also times alternating batch-one forward passes on one synthetic observation. This excludes descriptor computation, contour refinement, CAD construction and file I/O. Omit both flags for scores alone. The quality evaluator recycles workers between groups because the CAD kernel can retain substantial memory. Start with one worker on memory-constrained machines.
