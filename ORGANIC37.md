# Editable organic cages

Use this experimental path for a curved object whose shape is hard to express as a stack of extrusions. It builds a single faceted solid with up to 768 triangular faces by default. Its recipe retains the reduced vertices, connectivity and four editable controls. It cannot recover the designer's sketches, analytic surfaces or feature history. Keep a good native reconstruction whenever those features matter.

## Choose the available evidence

Run in the project environment with a fresh private directory for each output.

* For a [Gen-37 partial capture](FIELD37.md), pass the advisory probability archive written by the field model. It contains the registered box and the available camera mask. The converter accepts sides 32 and 64. A 32³ field is repeated twice along each dimension before filtering. Repetition adds no observations.
* For an existing complete Gen-22 capture, use the frozen Gen-28 occupancy checkpoint with oriented samples and three registered depth views. Supply the original NPZ.
* With a complete closed STL or OBJ in millimetres, use direct conversion. This path reads every triangle, including the original connectivity. Report it separately from prediction.

```sh
umask 077
p=.venv/bin/python
"$p" -m cadbench.organic37_capture "$FIELD_ARCHIVE" --output runs/cage37-partial
"$p" -m cadbench.organic37 "$CAPTURE" --field "$FIELD28" --output runs/cage37-predicted
"$p" -m cadbench.organic37 "$MESH" --output runs/cage37-mesh
"$p" -m cadbench.organic37 runs/cage37-mesh/recipe.json --height 1.1 --waist 0.95 \
  --taper 1.05 --twist-deg 8 --output runs/cage37-edited
"$p" -m cadbench.organic37 runs/cage37-edited/recipe.json --height 1 --waist 1 \
  --taper 1 --twist-deg 0 --output runs/cage37-restored
```

The controls are absolute. Omitted settings keep their previous values. Height scales Z about the bottom. For fractional original height t, the XY scale about the bounding box centre is waist raised to 4t(1−t), multiplied by taper raised to t. Rotation is t times the requested twist in degrees. Scale factors range from 0.5 to 2 and twist from −90° to 90°. Only existing vertices move. A layer without intermediate vertices cannot express a local bulge. Keep the previous recipe to undo any edit exactly.

## Reconstruction checks

For predicted occupancy, the converter pads the physical box with empty cells, smooths with a Gaussian of width 0.85 cells and extracts the 0.5 surface with VTK Flying Edges. It rejects empty, open, disconnected and inconsistently wound surfaces. A closed internal cavity with a separate shell is unsupported.

Reduction uses an area-weighted plane quadric at each vertex. Each edge offers both endpoints, its midpoint and a regularized least-squares placement. Greedy batches avoid moving adjacent stars together. A collapse needs exactly two common neighbours and must preserve local face orientation. The final manifold must retain its input tunnel count, stay within 5% of input volume and use at most half the original triangles. Use `--budget` to change the additional cap to a value from 8 to 1,024. Tight limits can cause abstentions.

Every STEP export checks the edited triangular shell, builds the solid, runs OCCT validity and self-intersection checks and repeats the CAD checks after reopening. Volume and tunnel count must agree with the edited recipe. A prediction can already have missing or spurious tunnels before reduction. Local details can move even if all checks pass. Inspect both the initial and edited solids before use. Store archives, recipes, STEP files, trained weights, source evidence and results privately.

## Paired replay

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
"$p" -m cadbench.organic37_benchmark --root "$RELEASE" --baseline "$GEN33_RESULTS" \
  --weights "$FIELD28" --workers 2 --output runs/cage37-evaluation
```

The runner checks release identity and reopens the archived [Gen-33](GEN33.md) candidates. The sparse arm compares against the original observation path. The full-mesh arm compares against section-assisted conversion, which already used the source mesh for acquisition. This benchmark fixes the old field weights to isolate the new representation. Evaluate newer probability archives separately.

For each arm the runner keeps the incumbent unless the new candidate passes the Gen-33 oriented support and registered depth improvement checks. A sparse proposal that disagrees with an incumbent tunnel count stays an alternative. The full-mesh arm can recommend a different count after checking it against the input shell. All recommendations require review. No reference overlap or surface score enters this decision.

The private report separates standalone cages, prior returns and the proposed selection. It counts abstentions as zero in all-project overlap. Returned means can compare different subsets. Read the coverage, tunnel matches, paired regressions, [surface F1 and distance](FIDELITY33.md) together. Every exported cage gets a 10% height edit and a reset, including proposals outside the recommendation set. A passing round trip checks recipe equality, volume and CAD validity. It does not establish local wall accuracy, arbitrary edit reliability or printability.

### Replaying an adapted field

For a historical release protected during Gen-37 training, run the end-to-end conversion below. This uses one deterministic example per project and checks split membership. Repeat in fresh output folders with `--condition sparse`, `x`, `y`, `z` or `points` for the corresponding training-study observation conditions. Keep the model and conditions fixed when comparing releases.

```sh
"$p" -m cadbench.organic37_replay --root "$RELEASE" --weights "$FIELD37" \
  --condition full --output runs/cage37-adapted
```

This test uses the learned 32³ field alone and attempts conversion without an incumbent. It counts failures as zero in all-project overlap and records why each conversion failed. Compare its returned STEP solids against the source mesh separately from voxel prediction quality.
