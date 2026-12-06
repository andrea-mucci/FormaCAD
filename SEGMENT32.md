# Gen-32 private printer segmentation study

This optional experiment measures transfer between publishers. It fits a fresh 2,401-parameter point classifier on one reviewed printer collection and tests on a separate publisher. It preserves the original [Gen-31 license gate and experimental protocol](SEGMENT31.md). The model starts from random weights. Historical releases supply exclusion checks only.

## Local use

Prepare two releases with [the Gen-32 intake procedure](INTAKE32.md). Supply every earlier bounded index directory in the exact order recorded during intake. In Bash, define `HISTORY_FILE` as a local text file with one directory per line.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t history < "$HISTORY_FILE"
python -m cadbench.segment32 --train "$PRINTER_TRAIN" --evaluation "$PRINTER_TEST" \
  --evidence "$EVIDENCE" --history "${history[@]}" --output runs/segment32-study
```

Use a fresh output directory. Preserve the reviews, licenses and credits. Keep both releases, all reports and the checkpoint private. This experiment grants no permission to publish weights or redistribute source assets.

Both releases must pass the intake verifier again. It checks the pinned Git trees, publisher role, license evidence, inventory, geometry, observations, protected identities and shape similarity. The evaluation release must exclude all supplied history. The training release must also exclude evaluation. The trainer accepts only the reviewed Prusa training role with an approved GPL label, explicit local permission and restrictions on redistribution and weight release. A matching license label alone is insufficient. Verify that the history list is complete. Similarity screening can miss related designs.

## Reading the results

The training control selects one geometric support feature and threshold. The learned model combines all 24 features. Both methods use the same sampled points, deterministic noise and connected patch labels. The classifier and control fit only on training samples. Evaluation uses one predetermined mesh per project, with 2,048 points per view. The noisy version reuses the same points and labels.

Read `evaluation/summary.json` for pooled point IoU, precision, recall and region matching. The labels approximate large planar surfaces in the tessellation. These scores measure segmentation. Test editable recovery on the same observations before changing generation defaults.

Load the checkpoint using `segment31.load(path, root=evaluation_release)`. The root check requires the exact evaluation index recorded in the study. Only the selected evaluation release is registered for this comparison. Keep the model separate from other checkpoints.
