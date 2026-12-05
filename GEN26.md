# FormaCAD Gen-26

Gen-26 estimates where material lies inside a part, chooses section heights from that estimate and builds editable CAD candidates. These include a continuous B-spline loft when neighboring contours can be matched. A learned occupancy field ranks the candidates without access to the original mesh.

The primary pipeline uses the unchanged [Gen-25 transformer](ADAPTIVE25.md) with 125,456 parameters, the [spline refiner](SPLINE25.md) with 3,537 and a new [occupancy network](FIELD26.md) with 3,601. Together they contain **132,594 parameters**. They train separately. Language editing and full-mesh recovery are unchanged.

- [Field training and private adaptation](FIELD26.md)
- [Continuous loft construction and checks](LOFT26.md)
- [Browser intake, review and split protection](CATALOG26.md)

## Try a reconstruction

Run from the repository root in the project Python environment. Use fresh destinations. Set ATTENTION and SPLINE to your local primary Gen-25 checkpoint paths, as described in the linked guides. Train the field once or set FIELD to an existing checkpoint.

```sh
umask 077
python -m cadbench.field26_train --output runs/field26
export FIELD=runs/field26/model.pt
python - <<'PY'
import numpy as np
from cadbench import demo23, organic16_mesh
np.savez('runs/cup26.npz', **organic16_mesh.targets(demo23.fixture('cup'))[1])
PY
python -m cadbench.generate26 runs/cup26.npz --attention "$ATTENTION" \
  --spline "$SPLINE" --field "$FIELD" --output runs/cup26
python -m cadbench.benchmark26 --attention "$ATTENTION" --spline "$SPLINE" \
  --field "$FIELD" --workers 2 --output runs/demo26
python -m cadbench.view26 --root runs/demo26 --output runs/examples26.html
```

For expensive geometry, both CAD commands accept `--loft-timeout 180`. This runs each optional loft attempt in a separate process and discards its temporary files if it exceeds 180 seconds. Other checked candidates remain available. The limit includes worker startup and applies separately to each loft source. It does not bound the polygon, spline or scoring stages. The default has no timeout. Record any limit when comparing runs.

Open the HTML locally to rotate and section the four examples. For another input, preserve the registered observation convention in `organic16_mesh.targets`. It uses millimetres, outward normals, a shared center and three masked depth images. The benchmark simulates these observations from meshes. Performance on noisy physical scans remains unmeasured.

Read `decision.json` before opening the selected directory. The action `ask` means no candidate could be ranked. For `review`, inspect `part.step` and the editable `recipe.json`. Rebuild an edited recipe in a fresh directory using the matching module.

| Candidate | Directory | Rebuild module |
|---|---|---|
| Fixed sections | previous/polygon | cadbench.sections23 |
| Refined periodic profiles | previous/spline | cadbench.spline25 |
| Variable-height sections | adaptive | cadbench.sections23 |
| Continuous walls | loft | cadbench.loft26 |

For example, run `python -m cadbench.loft26 runs/cup26/loft/recipe.json --output runs/rebuilt26` when the loft exists. Review clearances, wall thickness, scale and intended openings before printing.

## Inference

1. Estimate material scores on a 32 × 32 × 32 grid in the observation frame. Independently run Gen-25 to retain its checked polygon and spline candidates.
2. Partition the height axis into at most eight bands. For each possible band, sum the material scores down each column. The cheaper of filling and emptying each column determines its mask and expected error. Dynamic programming minimizes total error plus two cell errors per band. Retry with at most five bands if reconstruction fails.
3. Remove planar islands smaller than four cells and fill enclosed voids below that size. Keep the largest face-connected component only when it spans every band and loses at most 8% of occupied volume after cleanup. Thin walls and small openings remain vulnerable.
4. Convert contours to editable polygons. Check section counts, connectedness, inferred tunnel count, volume and reopened STEP. Try lofting through compatible sections, falling back to the fixed polygon recipe as a loft source if necessary.
5. Rasterize candidate solids in the same frame. Rank them by predicted material inside the candidate divided by occupied cell count plus predicted material outside. This score ignores excursions outside the box and can favor a high-volume match with incorrect openings. The decision records rejections and disagreements in tunnel count. All outputs require review.

## Measurements

On 40 held-out synthetic shapes the [field](results/gen26/field.json) achieved 94.97% mean grid intersection over union (IoU). The point and depth intersection baseline reached 91.55%. This measures occupancy before conversion to CAD.

The [editable demonstrations](results/gen26/registered.json) are familiar development examples. Both generations were rerun. Each case uses one common 96 × 96 scanline grid across the source and every candidate, so Gen-25 scores may differ slightly from previously published values.

| Four demonstrations | Gen-25 | Gen-26 |
|---|---:|---:|
| Reopened selected solids | 3 | 4 |
| Correct tunnel count | 3 | 3 |
| Mean volume IoU with refusals scored zero | 67.23% | 94.34% |

Three continuous lofts passed validation. Ranking selected the cup loft and three adaptive polygon stacks. On the three cases where both generations returned a solid, mean overlap improved by 4.23 percentage points. The holder illustrates the remaining risk. Its selected solid reached 95.75% overlap with an incorrect tunnel count.

For private comparisons add `--root RELEASE` to the benchmark. It selects one verified mesh per evaluation project. Only the scorer sees reference labels after generation. Report reused cohorts, new projects and familiar creators separately. For private adaptation, keep all evaluation indexes protected and compare the adapted field separately. A gain in grid IoU alone does not establish better CAD reconstruction.

Keep downloads, attribution records, reviews, private scores, case outputs and checkpoints local. Only synthetic aggregates belong in the public results directory.
