# Gen-33 surface fidelity

Run `cadbench.fidelity33.score(reference, candidate)` after the reconstruction is selected. Pass two registered arrays of shape (triangle count, 3, 3), in the same units and frame. For exported solids use triangles from the reopened STEP. Do not align, independently rescale or select a proposal with the reference.

The evaluator samples 4,096 points per direction by default. It stratifies total triangle area with a fixed random seed and samples uniform barycentric positions. Zero-area triangles are discarded. The VTK spatial index measures unsigned distance to the nearest point anywhere on a target triangle, including edges and interiors. The reference bounding box diagonal normalizes both directions. The evaluation introduces no extra dependency beyond the existing CAD environment.

* `mean` and `p95` pool equal numbers of distances from both directions. A value of 0.012 means 1.2% of the diagonal. Lower is better.
* `precision` is the fraction of candidate samples within 1% of the diagonal of the reference surface. `recall` checks reference samples against the candidate at the same tolerance. `f1` is their harmonic mean, zero when both are zero. Higher is better.
* `samples` records the count in each direction.

For paired comparisons report common returns and coverage separately. Average per-project scores with equal project weights. Distances are undefined on abstentions. A mean of per-project p95 values measures typical project tails and differs from the pooled percentile across projects.

These estimates depend on triangulation and sampling. A thin missing wall may occupy less than 5% of surface area, a large bounding box may hide small errors, and reversed normals are invisible. Duplicated faces count repeatedly. Continue reporting solid validity, overlap and topology alongside these measures. Manufacturing tolerances require separate dimensional checks.
