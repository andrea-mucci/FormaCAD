# Fine occupancy and opening diagnostics

The 6,593-parameter occupancy network estimates whether a point in the registered observation box is inside the object. It samples 64 cells along each axis by default. This gives eight times as many queries as the 32³ option. It still receives the same physical observations, so finer spacing cannot reveal a completely hidden wall by itself.

The input retains the 24 Gen-26 local tangent and depth features. Twelve additional values describe nearby surfaces. For each query, the model groups the twenty nearest outward normals by alignment with the closest sample. Normals with dot products above 0.75 join the aligned group. Values below −0.5 join the opposing group. Each group contributes its share of neighbors, nearest distance, weighted mean and spread of signed tangent residuals and weighted fraction of inside votes. The last two features measure a normalized nearest residual and a five-neighbor median. This separation lets thin walls provide evidence from both sides without averaging opposing normals into one tangent. Nearby folds can still be confused with opposite walls.

Two 64-unit hidden layers use SiLU. The sigmoid of the final logit gives a material score with no calibration guarantee. Inference chunks at 16,384 queries to bound temporary feature memory. Output arrays index Z, X, Y. Coordinates in the input world frame are available from the helper below.

```python
import numpy as np
from cadbench import field26, field27, observations23

with np.load("runs/input.npz", allow_pickle=False) as source:
    arrays = dict(source)
model = field27.load("runs/field27/model.pt")
scores = field27.predict(model, arrays, side=64)
_, _, _, center, span = observations23.frame(arrays)
xyz_mm = center + (field26.grid(64) - 0.5) * span
```

## Training and paired synthetic evaluation

Use fresh directories in the project Python environment. Supply the original synthetic [Gen-26 checkpoint](FIELD26.md) for comparison. The new network starts with randomly initialized weights.

```sh
umask 077
python -m cadbench.field27_train --parent "$FIELD26" --output runs/field27 --workers 2
python -m cadbench.field27_train --parent "$FIELD26" --evaluate-only runs/field27/model.pt \
  --output runs/replay27 --workers 2
python -m unittest tests.test_field27
```

The generator draws 192 training shapes in equal numbers from three families. These cover bodies with bores, lobed vessels and thinner curved shells. Each shape contributes 4,096 uniform grid samples and 2,048 samples from cells next to a material transition. The boundary band is the difference between six-neighbor dilation and erosion with empty padding. Binary cross entropy trains all weights for 1,800 AdamW steps of 1,536 samples, using seed 2701 and cosine learning-rate decay from 0.003 to 0.00025.

The [aggregate comparison](results/gen27/field.json) uses 48 separately seeded synthetic shapes, 16 per family. Training observations use 2,048 points, while test observations use 1,024. The script rejects repeated binary reference grids. These families are familiar and simulated. Test geometry supplies labels only after the observation generator has produced inputs. The benchmark thresholds scores at 0.5 and repeats coarse predictions over each corresponding 2 × 2 × 2 block. All four methods therefore use identical 64³ labels. Comparing both network versions at both resolutions separates the effect of query spacing from the combined architecture and training changes.

Volume IoU measures overlap. Boundary error measures the fraction of misclassified cells in the reference transition band. Component agreement compares six-connected material counts in 3D. At each of 64 heights the audit also counts four-connected material regions and eight-connected enclosed background regions. It reports exact region and opening pairs, exact opening counts and mean absolute opening count error. Each shape has equal weight. Empty sections contribute to these means. Neither matching counts nor high overlap guarantees correct tunnel connectivity, local thickness or editable CAD export.

### Raw occupancy results

The two runs agreed on overlap, boundary error and component matches. The second run also counted section openings. Scores below precede any CAD reconstruction or topology filtering.

| Field | Query grid | IoU | Boundary error | Correct 3D component count | Correct section count pair |
|---|---|---|---|---|---|
| Gen-26 | 32³ | 0.8278 | 24.75% | 37/48 | 65.27% |
| Gen-26 | 64³ | 0.8960 | 13.82% | 34/48 | 70.05% |
| Gen-27 | 32³ | 0.8320 | 24.32% | 26/48 | 59.73% |
| Gen-27 | 64³ | 0.9144 | 11.65% | 25/48 | 64.00% |

Most of the overlap improvement comes from finer sampling. At fixed 64³ resolution, thin-shell IoU increased from 0.7960 to 0.8452 and component matches rose from 6/16 to 10/16. Vessel IoU slipped from 0.9284 to 0.9255. Across all families, Gen-27 matched fewer component counts and section count pairs. Its average absolute opening count error fell from 0.3620 to 0.3333 even as the fraction of sections with exactly the right opening count fell from 86.10% to 83.20%. A downstream topology check remains important.

## Separate private adaptation

Freeze the browser training batch and all protected evaluation indexes before fitting. Use the original synthetic Gen-27 checkpoint. Supply the same Bash array of protected bounded directories used at intake.

```sh
python -m cadbench.adapt27 train --weights runs/field27/model.pt --batch "$BATCH" \
  --protected "${PROTECTED[@]}" --output runs/adapted27
python -m cadbench.adapt27 evaluate --weights runs/field27/model.pt \
  --adapted runs/adapted27/model.pt --parent26 "$FIELD26" --root "$EVALUATION" --output runs/adapted27/scores.json
```

Training verifies the batch, disallows chained private checkpoints and rejects duplicate normalized training meshes. It simulates registered measurements per mesh. Scanline parity supplies labels for 8,192 uniform and 4,096 boundary samples per mesh with seed 2702. Synthetic replay regenerates the first 32 training designs and verifies their reference hashes. Each of 150 AdamW updates uses 256 real cells and 768 replay cells at learning rate 0.0003 and update seed 2602.

The private manifest records the source shell genus and the tunnel estimate of the dominant connected region of each reference grid after filling sealed cavities. It also records the discarded fraction and filled cell count. This diagnostic can reveal topology loss from discretization before inference. Equal counts can conceal different openings. Training uses the original parity labels and never sees these audit values.

Evaluation checks the parent digest and protected index, excludes exact training matches, takes one mesh per project and reports mean grid IoU and the same boundary and count diagnostics for the original field at both resolutions and the adapted field at 64³. The optional `--parent26` adds the original synthetic Gen-26 field at 64³. All use a shared registered frame and reference lattice. Report familiar and new projects separately. Keep real scores, per-project records, inputs, rights evidence and all checkpoints local.

For new evaluation projects collected after the training split was frozen, omit `--adapted`. This mode accepts synthetic checkpoints only. It preserves the protected-index requirement for every private comparison.

```sh
python -m cadbench.adapt27 evaluate --weights runs/field27/model.pt --parent26 "$FIELD26" \
  --root "$NEW_EVALUATION" --output runs/new-grid27.json
```
