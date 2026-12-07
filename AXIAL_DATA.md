# Editable axial examples

**Historical research only.** Gen-53 retires learned initialization for supported single-cut drafts. Use `python -m formacad draft` for review. See the [paired decision](PAIRED_STOCK.md).

This experiment adds two stock primitives and one subtractive operation. A program describes a box or vertical cylinder with one centered circular cut from the top. The cut can stop inside the stock or go through it. All dimensions are in millimetres. Placement is the world-space XYZ midpoint of the stock bounds. The base follows from the midpoint and height.

The editable JSON fields are `solid`, `through`, `width`, `length`, `height`, `diameter`, `depth` and `center`. The cylinder links length to width. A through cut links depth to height. Use `formacad.kernel.axial_program.edit(program, **changes)` to propagate these links. Inconsistent explicit dimensions, nonfinite values, vanishing walls and invalid floors are rejected. Converting a through cut to a blind cut requires a smaller depth.

CadQuery builds the stock and tool through OCCT. A Boolean subtraction creates the bore. The checker requires one valid solid and shell, checks genus from the B-rep, measures the inner cylindrical face, checks placement and spans, and compares kernel volume to the analytic program volume. Export writes editable JSON plus STEP and validates the reopened STEP against the program. The JSON retains design intent. STEP preserves the resulting geometry.

## Frozen synthetic release

Generation used independent procedural code and seed streams. No older evaluation shape, recipe or observation was imported. The only shared acquisition component is the frozen sensor simulator. It applies the same pose perturbations, ray loss, depth noise and normal perturbations as the independent mechanical benchmark. OCCT supplies the triangulation. Point samples can see obscured faces. This controlled setting omits tilted nominal stock, off-center or multiple cuts, threads, arbitrary feature histories and real scanner artifacts.

All **736/736** requested examples built successfully. The 512 training, 96 validation and 128 test cases each have equal counts for the four stock and cut combinations. Nominal stock spans in X and Y range from 36 to 108 mm, and height ranges from 14 to 80 mm. Diameter is 16–64% of the narrower span. Blind depth is 18–84% of height. The three center coordinates vary independently over ±25 mm. These are within-family partitions. Success on this test does not establish generalization to new construction methods.

Each private NPZ contains six observation fields and a separate JSON label. The loader separates them. Verification checks the release checksum, per-file hashes, observation shapes and validity, expected deterministic labels, class balance and disjointness. It rejects repeated observation arrays and normalized program duplicates, ignoring translation, uniform scale and exchange of horizontal axes with ratios rounded to seven decimal places. This check cannot exclude all near duplicates. Keep the trusted release digest separately to detect deliberate replacement of both files and local checksums.

**STEP round-trip on supplied reference programs.** All 736 reopened successfully. Maximum absolute error over the five nominal dimensions and three center coordinates was below 1e-10 mm. This measures numerical serialization on known geometry only. It cannot establish reconstruction accuracy or manufacturing tolerance.

Run from the repository root with the [CPU environment](REPRODUCTION.md). Use a fresh private release directory outside Git. The optional STEP check discards temporary CAD files.

```sh
umask 077
python -m formacad.data.axial_examples create "$RELEASE" --workers 3
python -m formacad.data.axial_examples verify "$RELEASE"
python -m formacad.data.axial_examples verify-step "$RELEASE" --workers 3
python -m unittest tests.test_axial_program tests.test_axial_draft
```

## Export a draft for human review

Use a trusted local checkpoint. Supply an observation-only NPZ. The CLI rejects labels, extra fields, missing fields, invalid shapes and nonfinite inputs. The expected arrays are 512 XYZ `points_mm`, 512 corresponding unit `normals`, three 64 × 64 `depth_mm` maps and matching boolean `mask`, three camera-frame coordinates `center_mm` and a positive scalar `pitch_mm`. Views look down the positive X, Y and Z axes in that order. Depth is signed displacement from the camera-frame center on that axis. Invalid rays have zero depth and a false mask. The representation assumes millimetres and a roughly aligned part.

For a local smoke check, copy only the sensor fields from one validation observation to a fresh file. Set `RELEASE`, `OBS`, `CHECKPOINT`, `RAW_DRAFT` and `FITTED_DRAFT` to local paths. Use distinct new output directories outside Git.

```sh
umask 077
python - "$RELEASE" "$OBS" <<'PY'
import sys
from pathlib import Path
import numpy as np
from formacad.data.axial_examples import SHAPES

with np.load(Path(sys.argv[1]) / "validation/0.npz", allow_pickle=False) as source:
    with open(sys.argv[2], "xb") as destination:
        np.savez_compressed(destination, **{name: source[name] for name in SHAPES})
PY
python -m formacad.cli.axial_draft "$CHECKPOINT" "$OBS" "$RAW_DRAFT"
python -m formacad.cli.axial_draft "$CHECKPOINT" "$OBS" "$FITTED_DRAFT" --refine
```

**Raw network.** The default path uses the learned stock, cut and relative dimensions with an observed envelope for metric placement and spans.

**After solver.** The explicit refinement option uses numerical geometry fitting and preserves the initial prediction separately as `raw_network.json`.

**STEP round-trip.** Each successful output contains `draft/program.json`, `draft/part.step` and `draft/verification.json`. Reopening checks the exported proposal against its own parameters. A valid solid can still be the wrong design.

The top-level `review.json` always requires human review. Discard incomplete exports after any error. Check the primitive, orientation, dimensions, location, cut state and design intent independently before any use. No action is approved or sent to a machine. To rebuild an edited JSON program into a fresh local directory, run the following command.

```sh
python -m formacad.kernel.axial_program "$EDITED_JSON" "$NEW_CAD_DIRECTORY"
```

## Depth-only input

Use `--rays-only` with an NPZ containing exactly `depth_mm`, `mask`, `center_mm` and `pitch_mm`. Omit both point arrays when preparing that file. This mode back-projects visible pixels in the three calibrated views, estimates normals from adjacent valid depths and deterministically samples 512 oriented points. It cannot recover hidden surfaces. It remains a review-only draft and can be combined with `--refine`.

```sh
python -m formacad.cli.axial_draft "$CHECKPOINT" "$DEPTH_OBS" "$NEW_DRAFT" --rays-only
```

## Numerical draft without a checkpoint

For parts known to match this narrow program, the numerical fit can run independently. It computes the same neutral fallback as rung d from the deterministic training recipes. It requires no downloaded dataset or neural weights. The surface score is an uncalibrated discrepancy. Every output requires review.

```sh
python -m formacad.cli.axial_draft --solver-only "$OBS" "$NEW_DRAFT"
python -m formacad.cli.axial_draft --solver-only --rays-only "$DEPTH_OBS" "$ANOTHER_DRAFT"
```
