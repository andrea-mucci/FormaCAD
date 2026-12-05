# FormaCAD Gen-20

Gen-20 connects geometric observations and short edit instructions to editable CAD. Choose the path that matches the evidence you have. All commands run locally in the [project environment](GEN18.md). Use the [FreeCAD setup](FREECAD.md) for native exports. Use trusted inputs, fresh output folders and a restrictive umask. Check rights, units and orientation before processing community meshes.

| Available input | Recommended path | What it recovers |
|---|---|---|
| Upright point samples or three registered depth maps | [Neural generator](GENERATE20.md) | Five polygon sections with a learned outline and optional opening |
| Full triangular surface | [Adaptive reconstruction](ORGANIC20.md) | Variable sections, asymmetric contours, openings and analytic circles where supported |
| Full surface and a supported edit phrase | Mesh editing below | Recovered exterior with a model-selected interior operation |
| Existing generated recipe and precise dimensions | [Dimensional editor](GENERATE20.md) | Rebuild with specified height, opening scale or floor |

The generator is a separate transformer trained from scratch. The [Gen-19 retrieval encoder](UNIFIED19.md) remains frozen. Neither recovers arbitrary design history. Ordinary photos, unrestricted instructions, branching sculptures and automatic print approval are outside this milestone.

## Reproduce generation and mesh editing

Follow the [training and inference commands](GENERATE20.md) to create the checkpoint. The repository includes code, tests and [synthetic generator scores](results/gen20/generation.json). Keep real inputs, prompts, checkpoints and community evaluations local.

```sh
umask 077
python -m cadbench.edit20 runs/input.stl --weights runs/generator/model.pt \
  --text 'cut through' --native --output runs/through
python -m cadbench.loft19 build runs/through/before.json --output runs/before
```

The mesh editor renders three signed depth maps, samples 2,048 surface points and asks the generator for an operation and profile. A separate check rejects disagreement with the supported phrase. The adaptive fitter supplies exterior contours. Filling removes an opening. Cutting through extends an existing opening down to the base using corresponding sections. Adding a new opening uses the model's radial scale around each fitted center. A retained opening keeps measured inner contours where available. Multiple openings need manual selection and are refused. A new cavity uses the existing interior elevation nearest 12% height, adding a section for a two-level exterior. Review the reported floor in millimetres. Extreme taper, concavity and sparse sections can make an edit invalid.

Open part.FCStd to change Dimensions.Height and individual sections. Rebuild a modified recipe with the loft command. The new feature tree is an approximation. Keep the original mesh. A valid solid can still be a poor fit.

## Compare material and slice locally

```sh
python -m cadbench.sections20 runs/input.stl --cad runs/before runs/through \
  --credit 'Local source and processing notes' --output runs/sections.html
python -m cadbench.slice20 runs/through/part.step --output runs/slice.json
python -m cadbench.slice20 runs/through/part.step --fine --output runs/fine.json
```

The offline viewer restores each reopened STEP to its recorded source frame and samples 61 horizontal cross-sections. Use matching millimetre inputs. Its pixel overlap describes one section. For material volume comparisons use the [scanline benchmark](ORGANIC20.md).

The optional dry run requires a trusted PrusaSlicer executable, tested with 2.9.4. Supply its path with `--slicer` if necessary. It uses a fresh configuration, an illustrative 220 × 220 × 250 mm bed, no supports, two perimeters and 15% infill. The default assumes a 0.4 mm nozzle and 0.2 mm layers. Fine assumes a 0.25 mm nozzle and 0.1 mm layers. Other settings inherit slicer defaults. It discards temporary G-code. The report checks positive XY extrusion on each nominal layer and final height within half a layer plus numerical tolerance. A flag calls for inspection. Even a pass cannot establish continuous walls, safe temperatures, strength or adhesion. Inspect the slicer preview on the actual printer profile.

## Independent evaluation

```sh
python -m cadbench.transfer20 --root runs/reviewed-release \
  --weights runs/generator/model.pt --count 24 --output runs/transfer.json
python -m unittest tests.test_generate20 tests.test_edit20 tests.test_organic20 \
  tests.test_sections20 tests.test_slice20 tests.test_transfer20 tests.test_cards20
```

Transfer requires a reviewed [evaluation release](UNIFIED19.md) with source meshes and matching provenance. Selection uses a fixed hash order and distinct project and family labels. The model sees points, views or both, without a text cue or mesh fitting. The evaluator reopens each STEP, restores the frame and measures material overlap. Failed predictions count as zero. Keep the full denominator. Distinct labels cannot ensure independent creators or unrelated geometry. The depth renderer now batches projected triangles under the original work limit.

## Optional human descriptions

```sh
python -m cadbench.cards20 --kit train --output runs/writing.html
python -m cadbench.cards20 --kit test --output runs/independent.html
python -m cadbench.cards20 --collect runs/responses/*.json --output runs/review.jsonl
```

Each offline kit shows six before and after cross-sections without suggesting phrases. Use separate writers for the two kits. Collect all submissions together so validation can reject reused aliases across splits. Writers choose a pseudonym and confirm authorship and local consent. The importer verifies the pair IDs and joins each response with its recipes. Review meaning and provenance manually. Self-attestation cannot establish independent authorship. These responses are reserved for a future language experiment. The current generator uses synthetic phrases only.

## Next validation

Gather independently phrased edits and shapes with off-center or multiple openings. Evaluate unfamiliar writers and families separately. Train a confidence check that can request a full mesh or decline a poor reconstruction. Compare against direct fitting and simple geometry rules before increasing model size.

### Recovering responses from the original kit

The first release accidentally showed unchanged geometry on cards 1–3 in both splits. The corrected kit derives the starting operation from each actual recipe and checks all six directed changes. Preserve original submissions for audit. Only reuse reviewed text when the full geometry pair ID is unchanged. The following example retains cards 4 and 5 after individual review. Change the numbers to suit the submission.

```sh
python -m cadbench.cards20 --kit train --previous runs/original.json --keep 4 5 --output runs/revised.html
```

Keep the personalized form private. Ask the original writer to complete the remaining cards and submit the corrected batch. The standard importer rejects old or mixed IDs. Keep superseded responses outside the collection input directory.
