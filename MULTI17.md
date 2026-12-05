# Matching language to organic surfaces

Gen-17 includes a small retrieval experiment trained from random initialization on procedural geometry. It answers a constrained question. Given a description, which existing surface fits best? The reverse query selects a candidate description for a shape. A high score only ranks the supplied candidates. The model has no calibrated rejection threshold, dimensional reasoning, editable history recovery or free-form caption generation.

## Try retrieval locally

Run from the repository root in the project Python environment. The example creates two closed surfaces from editable recipes, validates them with the [Gen-16 mesh pipeline](ORGANIC16.md), and saves point and view arrays.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np
from cadbench.multi17_shapes import radial
from cadbench.organic16_mesh import targets

out = Path("runs/shape-search")
out.mkdir(parents=True, exist_ok=False)
for name, profile, surface, height in [
    ("one", "pear", "twisted", 78),
    ("two", "ball", "smooth", 26),
]:
    tri = radial(profile, surface, width_mm=46, height_mm=height)
    meta, arrays = targets(tri)
    np.savez_compressed(out / (name + ".npz"), **arrays)
    print(name, meta["extent_mm"])
PY

python -m cadbench.multi17 rank --text 'a tall twisted pear' --files runs/shape-search/*.npz
```

Change the dimensions, relief, phase or angular resolution in the recipe to regenerate the mesh. Width controls the larger horizontal extent. The recipes are closed triangulated surfaces. Manufacturing suitability, wall thickness, overhangs and load capacity require separate review.

For real sources, run the local permission and geometry checks first. Pass only trusted, validated NPZ files. The rank command reads arrays directly and cannot verify permission records. Keep paths and any results derived from private inputs local. Select `--modality points`, `views` or `fused` (default). All three use the same complete input format.

In Python, `cadbench.multi17.load()` returns an evaluation model on CPU. `model.encode_text(captions)` and `model.encode_geometry(paths, modality="points")` return unit vectors with 32 components. Multiply the geometry matrix by the transpose of the caption matrix for shape-to-text similarity. The public weights contain only synthetic training.

## Controlled language

| Attribute | Accepted terms, paired by training examples |
|---|---|
| Profile | ball / sphere, pear / teardrop, acorn / nut, hourglass / waist, mushroom / toadstool, spindle / seed |
| Proportion | squat / flat, balanced / medium, tall / elongated |
| Surface | smooth / plain, fluted / ribbed, twisted / spiral |

The encoder reads a binary presence vector for these 24 terms. It ignores word order, negations, numbers and other words. It rejects queries with no recognized terms. Contradictory or incomplete terms can still produce rankings. Some names are visual analogies. For example, “nut” describes an acorn profile here.

## Architecture and training

The model has 39,500 trainable parameters across three branches.

- A two-layer language network embeds the term vector.
- A shared point network processes centered XYZ coordinates and unit normals. Mean and maximum pooling remove point ordering.
- A convolutional network processes three signed depth maps and their masks. Coordinates and depth share the same isotropic scale from the Gen-16 frame. Absolute size is intentionally discarded.

The fused vector is the normalized sum of unit point and view embeddings. Training averages symmetric text-to-geometry and geometry-to-text cross-entropy over all three geometry representations at temperature 0.075. Each batch contains one randomly selected mesh and description per training combination, avoiding competing positives. Training uses AdamW for 225 updates on CPU. The ablations select branches of the same trained network.

## Reproduction and interpretation

```sh
python -m cadbench.multi17_train --output runs/multi17-rebuild
cmp runs/multi17-rebuild/multi17.pt weights/multi17.pt
cmp runs/multi17-rebuild/multi.json results/gen17/multi.json
python -m unittest tests.test_multi17
```

Use a fresh directory. Exact bytes depend on the numerical environment. The trainer has no external input path. It generates 108 training meshes across 36 attribute combinations and renders 512 surface samples and three depth maps per mesh. It checks normalized mesh fingerprints for duplication. The 54 gallery meshes use new dimensions, aspect perturbations, and a new description template with familiar terms. Each query ranks all 54 candidates, including when reporting the 18 combinations withheld from training. Ties receive the worst matching rank. Uniform guessing averages one correct first choice in 54.

| Upright gallery | Text to shape, first choice | Shape to text, first choice |
|---|---:|---:|
| Randomly initialized fusion | 2/54 | 1/54 |
| Points and normals | 54/54 | 53/54 |
| Depth and masks | 45/54 | 45/54 |
| Fusion | 54/54 | 50/54 |

With fusion, 18/18 withheld combinations matched in the forward direction and 14/18 in reverse. Points alone performed best overall. The [full report](results/gen17/multi.json) includes top-five counts, mean reciprocal rank and a pose stress test. The gallery shares six familiar profile generators and one tessellation scheme. These results cannot establish generalization to independent designs, arbitrary descriptions or sculpted scenes.

When the same gallery is rotated 90 degrees about X before resampling and rendering, fusion drops to **5/54** for text to shape and **1/54** in reverse. Align objects to their intended upright frame before searching. Future evaluation should include independent creators, pose augmentation, richer language and explicit rejection of unfamiliar shapes.

## Optional rotation training

Use `--weights weights/pose17.pt` with the rank command, or `load("weights/pose17.pt")` in Python. The default checkpoint stays available for upright designs. Both checkpoints use exactly the same vocabulary, input format and network architecture.

```sh
python -m cadbench.multi17 rank --weights weights/pose17.pt --text 'a tall twisted pear' --files runs/shape-search/*.npz
python -m cadbench.multi17_pose --output runs/pose17-rebuild
cmp runs/pose17-rebuild/pose17.pt weights/pose17.pt
cmp runs/pose17-rebuild/pose.json results/gen17/pose.json
python -m unittest tests.test_pose17
```

This run samples 24 orientation-preserving axis permutations for each of the same 108 training meshes. It rotates points and normals together. It renders both sides of every axis so that newly visible surfaces have the correct depth and silhouette. An asymmetric test mesh checks all 24 variants against independent rendering. These orientations preserve handedness and add no new designs.

The [pose report](results/gen17/pose.json) compares the original checkpoint with two 600-update runs from identical initialization. The upright control uses the same mesh and caption draws as the augmented model. Each evaluation ranks 54 held-out shapes in a single orientation against 54 descriptions. The sideways orientation occurs in augmented training. The 35° rotation about X is unseen. These are three views of the same test set, so report them separately.

Each cell gives correct first choices out of 54 with fused embeddings, in text-to-shape / shape-to-text order.

| Training | Upright | Sideways | Oblique |
|---|---:|---:|---:|
| Original, 225 updates | 54 / 50 | 5 / 1 | 21 / 9 |
| Upright control, 600 updates | 54 / 52 | 6 / 1 | 19 / 11 |
| Cube rotations, 600 updates | 50 / 47 | 50 / 42 | 10 / 12 |

Choose the optional checkpoint when objects may rest on different axis-aligned faces. The sideways gain comes with weaker upright performance. At 35° the augmented model loses text-to-shape accuracy even against the original model. General rotation robustness remains open.
