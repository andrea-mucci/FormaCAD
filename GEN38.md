# FormaCAD Gen-38

[Data admission](INTAKE38.md) · [Spatial fusion](FUSION38.md) · [Topology checks](TOPOLOGY38.md) · [View acquisition](VIEW38.md) · [Shared model](SHARED38.md)

Gen-38 trains a model that uses the same spatial representation to estimate occupied material, reconstruct a limited parametric family and interpret short edit requests. It also tests two ways to resolve uncertainty. A fluted part can be observed from below. For more general solids, the designer can confirm how many through tunnels should survive conversion.

## Choose a workflow

| Available evidence | Command under cadbench | What to expect |
|---|---|---|
| Registered oriented points with optional depth images | fusion38 then topology38 | Occupancy field, a review decision and sometimes an editable faceted STEP solid |
| Fluted part, three axial images, registered points and short edit | shared38 | Material field, editable fluted draft and an edit proposal or question |
| Same fluted family with access to another view | view38_generate | A draft or a request for underside evidence |
| Reviewed fluted draft and confirmed final count | revise38 | Separate edited recipe, observations, STL and optional STEP |
| General mechanical feature graph or tool planning | [Gen-36](GEN36.md) and [Gen-35](GEN35.md) | Earlier constrained native reconstruction and tool workflows |

A valid STEP file can contain the wrong openings. Inspect the source, proposal and reopened result. The general converter may abstain. Neither a high overlap score nor matching tunnel counts establishes exact local geometry.

## Data and evaluation

* Screen each real release against rights evidence and earlier project, creator and geometry identities. Keep training, historical development and later independent evaluation separate. Preserve credits and quarantine unresolved native files.
* Compare source topology with raster targets at several resolutions. Two different meshes can become identical at the learning resolution. Remove redundant training grids and keep the underlying source exclusions.
* Train matched spatial models with and without local Euler supervision. Report component, tunnel and cavity agreement as well as volume overlap. Compare STEP converters on the same fields. Keep perfect-answer clarification experiments separate.
* Train the editor on paired captures. Compare the acquisition policy with always requesting, never requesting and a uniform policy at the same expected budget. Include direct opening measurements as a control.
* Train the combined model with real occupancy and procedural edit supervision. Test both parent networks, retention on earlier tasks and sensitivity to removing or swapping learned spatial tokens. No human responses were added in this generation.

Only code, instructions, tests and procedural findings belong in the public repository. Keep private inputs, inventories, evidence, attribution records, learned checkpoints, generated files and real evaluation reports local. Use fresh private destinations and trusted local checkpoints. The source rights and consent rules continue to apply to derivatives.

## Release decision

Keep source review enabled. The combined checkpoint improved fluted occupancy topology but slightly reduced editable recipe overlap and retention on other procedural families. Use the separate editor when underside evidence is available. Prefer measured counts for ideal flat end faces. Treat the general converter as a proposal generator until independent source checks establish the intended openings.

## Regression checks

The local suite passed 1,253 tests. Native reconstruction passed all 18 fixtures and 90 states. The recovery benchmark passed 96 held-out designs, 288 edits and their reversals. Its native replay passed 128 states and the audit verified 256 artifact hashes. The benchmark now serializes in-process CadQuery oracle comparisons after a concurrent overload dispatch failed. Isolated native builds can still run concurrently.

Both planners handled all 29 live tasks. The guarded policies passed 1,200 simulated jobs each and the 2,016 combinations of tools and requirements, including the outage replay. These regressions exercise earlier subsystems independently of the new shared model.

Run the full Python suite with the CAD runtimes installed. The earlier milestone guides document their individual benchmarks.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -t .
ruff check cadbench tests
```

## Next priorities

Test local 64³ refinement around uncertain walls and openings against the original surface. Collect independent creators and capture conditions, including true partial scans. Compare a trained disconnected control with spatial cross-attention at matched compute. Add verified native edit histories, parent references and attachment-plane prediction. Keep structural screening, slicing and execution planning on the [engineering roadmap](ROADMAP34.md).
