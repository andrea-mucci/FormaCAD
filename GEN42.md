# FormaCAD Gen-42

> Historical experiment. See [the independent controls](GEN43.md) and [tracked reproduction commands](REPRODUCTION.md). The recurring 20 edit phrases use a 34-word vocabulary with 0% out-of-vocabulary tokens. They are retired from generalization testing.

[Shared transformer](SHARED42.md) · [Dataset intake](INTAKE42.md) · [Faceted solver](PRECISION42.md) · [Reconstruction and drawing checks](RECONSTRUCT42.md)

Gen-42 trains the shared editor to use differences between a rendered draft and registered observations. It also adds two numerical fitting routes and an independent check of where each upper opening ends. Use the input type to choose a route.

| Available input | Recommended starting point |
|---|---|
| Reviewed STEP in the supported smooth family | Recover an editable recipe from measured sections using [profile41](INDUSTRIAL41.md) |
| Registered observations of smooth lofts | Run [reconstruct42](RECONSTRUCT42.md) with the smooth solver and independent drawing limits |
| Registered observations from the original faceted generator | Use the faceted solver, which can exploit the known triangulation |
| Repeated plate measurements with known driver changes | Use [mechanical recovery](MECHANICAL41.md) when its registration and coefficient assumptions hold |
| A proposed STEP and a drawing | Check individual dimensions, web sections and paired endpoints. Review the retained draft before any fabrication |

The shared model proposes geometry and edits. The solver can revise both continuous parameters and discrete channel choices. The CAD kernel constructs and reopens the result. The inspection code can hold a proposal for a missing measurement or a failed limit. Keep the proposed recipe, numerical fit, STEP transfer and independent target comparisons separate when interpreting results.

## Evaluation protocol

1. Freeze new source groups, exclude prior geometry and keep all views of a design together. Use real meshes for section supervision. Their editable histories are unknown.
2. Compare the parent, a matched continuation without render differences and the feedback continuation. Use the same held-out designs and paired depth conditions across fits. Measure geometric overlap, dimensions, discrete state, editing and clarification separately.
3. Replay historical captures, test independently tessellated STEP and measure fresh end-to-end exports. Count every attempted design, including holds and failures. Evaluate additional measured locks separately.
4. Rerun native mechanical recovery and STEP inspection. Deliberately cross outlet assignments while preserving the independent coordinate limits. Require the new inspector to detect the error.
5. Keep raw inputs, detailed runs, weights and source evidence local. The repository contains implementation, tests, instructions and selected aggregate procedural results. Published code requires locally trained weights and approved datasets for full reproduction.

Use the linked guides for commands. The regression suite runs in the repository CPU environment.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests -t .
ruff check cadbench tests
```

## Scope

The capture studies assume a registered, upright fluted family, known scale, three depth views, oriented points and exact visibility masks. The STEP tests share a kernel family with the generator. The additional measurement experiment uses rounded nominal values. None of these studies establishes physical manufacturing accuracy. Check datum registration, tolerances, clearances, materials and process capability independently.

## Precision findings

* On the twelve earlier noisy captures, competing layout search recovered all twelve layouts. Ten met the selected ±0.10 mm dimensions, up from four. At ±0.01 mm the count rose from two to three. This retrospective solver uses the original generator's triangulation.
* On eighteen new independently tessellated smooth designs, the smooth solver recovered every layout. Two met ±0.10 mm. Supplying three or four rounded nominal measurements raised the count to eighteen, with fourteen still passing when five intermediate sections were included. None met ±0.01 mm across those sections.
* On thirty registered STEP inputs, all reconstructions and height edits passed the selected ±0.01 mm checks. Pairing upper openings with their actual terminals detected all forty deliberately crossed drawings that passed separate endpoint checks.
* With the known coefficient grid, the [mechanical regression](MECHANICAL41.md) again matched all 216 held-out edits within ±0.001 mm. Unrestricted least squares matched 18. All 360 adverse cases were refused.

These tasks supply very different amounts of information. Use native geometry when available. Request critical interface dimensions and at least one independent interior section when working from observations.

On twelve further faceted designs, neither raw neural arm met all selected dimensions within ±0.50 mm on any design. After numerical fitting, both arms reached 12/12 at ±0.01 mm with clean depth and 7/12 at ±0.10 mm with noisy depth. Keep independent drawing checks in the workflow. See the [full comparison](RECONSTRUCT42.md) for holds and transfer fidelity.

The native mixed-feature rerun verified 90 states across 18 fixtures. An earlier concurrent pass verified 77 states before two fixture workers timed out. The repeat used the same timeout.

## Model decision

Keep the feedback checkpoint experimental. Across two fits on 96 held-out designs, noisy overlap rose from 80.51% with the matched direct control to 83.97% with feedback. Radius error fell from 1.350 to 0.592 mm. Layout accuracy fell slightly, and the guarded editor still proposed 232 wrong edits across 3,840 noisy requests. Each checkpoint contains 6,304,162 trainable parameters and a frozen 6,093,261-parameter proposal model. The [shared study](SHARED42.md) gives the controls and uncertainty estimates.

Next, preserve reliable observed dimensions explicitly, evaluate competing layouts against additional measurements and calibrate clarification on independent designs. Repeat the comparison on unfamiliar geometries before increasing model width.
