# Connected refinement and neural surface previews

The Gen-28 occupancy network already estimates where a surface crosses a coarse cell. At 128³, accepting every predicted child can split a thin bridge, merge nearby walls or seal a channel. Gen-29 tests how much of this detail survives if every edit must preserve the topology of the filtered 64³ prediction. The network and its 6,593 weights are unchanged. The new work is constrained inference and triangle extraction from the learned field.

## Run

Use the project environment and a synthetic Gen-28 checkpoint trained as described in [FIELD28.md](FIELD28.md). Use a private output directory. The input contains registered points, outward normals and three depth views in the [Gen-28 convention](GEN28.md). The standalone preview command is diagnostic and bypasses the integrated generator's observation support check.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.field29 runs/observations.npz --weights "$FIELD28" --output runs/preview.stl
python -m cadbench.field29_eval --weights "$FIELD28" --output runs/demo-field29 --workers 2
python -m cadbench.field29_eval --weights "$FIELD28" --synthetic --output runs/test-field29 --workers 2
python -m cadbench.field29_eval --weights "$FIELD28" --root "$RELEASE" --output runs/real-field29 --workers 2
```

Choose fresh destinations. Start with a single worker on memory-constrained machines. Large subdivided meshes can exceed a million triangles. The evaluation stores full private geometry, which can require gigabytes. Do not commit these runs.

## What is preserved

1. Query the same registered local network as Gen-28. Its uncertain parent selection adds at most 98,304 child queries to 262,144 parent queries. The dense 128³ buffer holds repeated parent values elsewhere. Query savings do not bound CPU time or peak memory.
2. Form a target from 60% of those raw scores and 40% of a Gaussian average with standard deviation 0.72 fine cells. Begin with each filtered parent decision repeated in its eight children.
3. Consider only cells where the target changes the decision. A flip needs exactly one face-connected material group touching the center in the surrounding 18-neighborhood and one 26-connected air group in the surrounding 26-neighborhood. Exclude the center from both tests. Treat the padded exterior as air. Cells with the same parity along all three axes can be processed together because none lies in another's stencil. Revisit blocked changes until no further flip passes. The order can affect the result.
4. Independently check the final counts of components, tunnels and enclosed voids against the parent grid. Tunnels follow from the Euler characteristic of the face-connected voxel-center complex. This convention separates diagonal material contacts. It does not imply agreement with the original physical topology.
5. Extract an interpolated isosurface with VTK marching cubes, after keeping scores at least 0.05 away from the threshold. Check closed directed edge pairs, one link cycle per vertex, shell count, orientation, nondegenerate faces and aggregate Euler characteristic. If shell count or Euler disagrees, retry on a subdivision in which inserted edge, face and cube centers use the minimum incident score. Reject remaining failures. This subdivision spends memory without adding neural queries.

The returned scores encode accepted signs for extraction. Do not interpret them as calibrated probabilities. A mistaken parent topology remains mistaken, including fragments and missing tunnels. The mesh can contain multiple shells. Its checks do not certify geometric accuracy, freedom from self-intersections, wall thickness or printability. STL is a preview without an editable feature history.

## Benchmark interpretation

The default four fixtures are development examples. The synthetic option repeats 48 familiar analytic test designs with an exact solid predicate sampled on the finer lattice. Real evaluation selects one mesh per reviewed test project before inference and simulates registered observations from that mesh. A fine-grid reference may itself disconnect thin or inclined walls. Report continuous CAD topology separately.

Each case stores the reference signature, query count, blocked and accepted changes, mesh size, errors and a hash of its NPZ. Arrays use ZXY order for scores and XYZ for coordinates. The analytic set uses arbitrary unit boxes. Registered cases use millimetres. For each method, IoU compares occupied cells and section agreement compares material and opening counts across horizontal slices. Exact topology requires all three digital counts to match. A matching count need not identify the correct location or shape of a hole.

| Method | Measurement |
|---|---|
| parent | Filtered Gen-28 decisions repeated on the 128³ evaluation lattice |
| sparse | Direct Gen-28 child substitutions on that lattice |
| projected | Gen-29 after the constrained flips |
| surface | Extracted triangles rasterized independently on the same lattice |

If a mesh scanline lands on a vertex and produces an odd number of crossings, retry the mesh scan with a fixed offset below one millionth of a cell. Keep the reference fixed. Surface averages count successful extractions only. Report the denominator alongside them. Agreement at cell centers cannot measure subcell interpolation quality. The benchmark measures diagnostic previews before any downstream export refusal.

## Synthetic results

All 48 analytic designs and four development fixtures produced checked meshes. Their re-rasterized aggregate scores matched the projected grids. The [aggregate results](results/gen29/field.json) include the 16 thin-wall designs as a subset of the 48.

| 48 analytic designs | Parent | Sparse | Projected |
|---|---:|---:|---:|
| Mean volume IoU | 88.53% | 90.94% | 91.07% |
| Correct material component count | 43 | 5 | 43 |
| All three topology counts correct | 18 | 2 | 18 |
| Mean fraction of sections with both counts correct | 76.95% | 55.09% | 64.21% |
| Error near the reference boundary | 29.81% | 22.71% | 22.56% |

Among the 16 thin-wall designs, projection raised sparse IoU from 84.39% to 84.59% and recovered the parent component count on every design. That count matched the reference in 15 cases. Only one matched all three topology counts. Protecting connectivity can retain spurious holes as well as real openings. Improving the coarse topology estimate is therefore a priority. A follow-up should test when independent observations justify changing that estimate.
