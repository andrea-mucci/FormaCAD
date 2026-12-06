# FormaCAD Gen-41

[Mechanical recovery](MECHANICAL41.md) · [Geometry feedback](FEEDBACK41.md) · [Shared training](SHARED41.md) · [Industrial inspection](INDUSTRIAL41.md) · [Dataset expansion](INTAKE41.md)

Choose the workflow by the evidence available. All outputs require review. Keep source files, observations, manifests, model weights and detailed inspection reports local.

| Available evidence | Workflow | Main limitation |
|---|---|---|
| Registered STEP series and known driver changes for a plate | Recover circular features, placements and editable dimension links with the mechanical workflow | Restricted wall geometry, aligned datums and a coefficient prior |
| One smooth STEP solid in the supported fluted family | Fit a parametric recipe to measured sections with profile41 | Fixed family, orientation and units. A single solid cannot reveal the original construction history |
| Registered points, normals and three axial depth images | Use feedback41 to predict a correction and optionally fit against the observations | Unknown topology or a wrong discrete family choice can survive correction |
| Drawing dimensions, tolerances and a proposed STEP | Check per-feature limits and transverse spacing with inspect41 | Sampled sections and selected dimensions leave other properties unverified |

These are separate experiments. The feedback network is paired to the specific Gen-40 editor used to generate its training drafts. The shared study continues two 6.09M Gen-40 checkpoints. It compares the effects of additional real shapes and a differentiable geometry loss. The 213M weights remain available for future comparisons. Gen-40 found no reliable gain from that width on the supported family.

## Reproduce checks

Use trusted local inputs, fresh output destinations and the environment described in each guide. Never execute downloaded macros or scripts. Native replay requires the isolated Linux workers described in [Gen-34](GEN34.md). Keep training and evaluation releases separate, including all views and revisions.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests -t .
ruff check cadbench tests
```

Record failed proposals and requests for clarification alongside successful exports. A close match to an input STEP is a different task from estimating dimensions from images. Neither establishes physical print accuracy. For production work, obtain the drawing, datum system, material and process requirements. Inspect critical interfaces and verify fabricated parts independently.

## What the measurements support

* With known drivers and the matching coefficient grid, mechanical recovery reproduced 216 of 216 held-out edits within 0.001 mm. Removing the grid assumption reduced that count to 18. Confirm the permitted relationships before using this solver.
* With one registered smooth STEP, all 18 fresh fluted solids passed the selected 0.01 mm checks before and after a height edit. This route uses numerical recovery from native geometry.
* With registered captures, learned feedback raised mean 48³ overlap from 0.810 to 0.917 on 96 fresh synthetic designs. The correction leaves discrete choices fixed. On twelve clean cases, adding numerical fitting to the feedback workflow met all selected nominal dimensions within 0.01 mm on eight. With 0.10 mm depth noise, only two passed.
* A STEP can preserve an incorrect predicted recipe accurately. Keep prediction error, export fidelity and physical inspection separate. Use independent measurements to lock critical dimensions. Ask for a section or floor elevation when internal geometry lacks evidence.

## Next priorities

1. Train alternatives for through versus blind channels and opening counts under missing views, depth noise and registration error. Evaluate when the model should request another view or a specific dimension.
2. Compare candidates against drawings, retained observations and edit constraints. Test selection on independent designs and include rejected or ambiguous cases in every denominator.
3. Expand native histories across authors and CAD systems. Verify recomputation, sketches, attachment frames and changed dimensions before admitting supervision. Hold out whole families and creators.
4. Repeat the correction study with the selected shared editor and compare model sizes at matched compute only after the precision and noise tests improve.
