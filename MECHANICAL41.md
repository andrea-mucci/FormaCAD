# Gen-41 reconstruction from circular wall measurements and STEP series

The [Gen-36 solver](GEN36.md) starts with identified groups, parent links and aligned fields. This workflow starts from an unordered set of full vertical cylindrical walls in each measured state. It recovers an editable plate proposal, including likely parent bosses, reflected groups, signed local offsets and affine responses to multiple drivers. The same inference can run on a series of reviewed STEP exports. It uses a deterministic geometric prior. The procedural training partition is available for later learned reconstruction.

## Scope and assumptions

* Use a rectangular plate centered on the XY origin with its bottom at Z zero. Supported operations are plain circular bosses, through holes and flat-bottomed pockets on the plate or a boss. Cylindrical walls must cover a complete revolution and stay distinct. The graph must remain valid in every probe. Use the earlier reviewed graph paths for inclined features, fillets, slots and other operations.
* Supply the same named **independent** drivers, including width, depth and thickness, for each state. These values are trusted. Vary them independently and record at least four more states than drivers, up to 128 states. Only change dimensions. Keep coordinate registration fixed and preserve wall identity physically. The first state is the nominal design.
* Supply a positive bound on center travel from the first measurement, including measurement uncertainty. Use small enough probe steps to make assignment unique. Every one of the five measured scalars per wall must lie within the stated absolute error bound of its nominal value. The solver supports positive bounds up to 0.01 mm with a numerical slack of 0.000000001 mm. The solver does not estimate instrument uncertainty.
* This experiment assumes that **absolute wall coordinates, limits and diameters** are affine functions of the drivers. Slopes and constant terms must be multiples of 1/16, dimensionless for slopes and in mm for offsets. Driver values themselves need not use that grid. Choose this solver only when this prior is defensible. Other laws can agree on a finite set of probes. A successful fit cannot identify the original sketch history or establish a manufacturing tolerance.

## Local commands

Use the repository CPU environment and the [native CAD setup](GEN34.md). Choose new destinations under ignored local storage. Keep source files, measurements, generated cases, logs and editable outputs private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
p=.venv/bin/python
d=runs/demo-mechanical41
"$p" -m cadbench.mechanical41_study --output "$d" --train 288 --test 72 --live-count 4 --jobs 2
"$p" -m cadbench.mechanical41 "$d/example.json" --output "$d/from-walls"
"$p" -m cadbench.mechanical41_step "$d/test-0/series.json" --output "$d/from-step"
```

Use `--live-count 0` to skip all STEP and native execution. The example wall file contains the schema `formacad.circular_measurements41.v1`, tolerance_mm, travel_mm and states. Each state has parameters and walls. A wall has X and Y center coordinates (`x`, `y`), diameter, lower and upper absolute Z limits (`low`, `high`) and a Boolean `outside`. True means material lies inside the cylinder at its outer wall. False means the wall bounds a cut. Use millimetres. Omit all IDs, local coordinates, group names and source relationships. Each state can use a different ordering.

For STEP input, use a trusted local series manifest with tolerance_mm, travel_mm and states. Each state has parameters and a file path relative to the manifest. The adapter copies the selected files and parses them in a read-only isolated worker. It checks the stock frame, measures analytic surfaces and determines material side from the radial direction of the oriented normal. It rejects unsupported surfaces. Reconstructing the whole solid at every supplied state and comparing against the input also catches unexplained planar cuts that a cylinder table alone could miss. Kernel comparison uses its own numerical criteria. Large series can exceed the existing isolated worker limits. A failed worker produces no approved proposal.

Inspect review.json, request.json and the supplied measurements. Confirm the dimensions, proposed symmetry, attachment, edit domain and intended construction before rebuilding. Use the following command only after review.

```sh
"$p" -m cadbench.native34 "$d/from-step/request.json" --output "$d/rebuilt"
```

The recovered graph uses the existing [edit and undo](GEN36.md) workflow. Independent drivers are editable. Derived dimensions follow the inferred expressions. A local child lock can still move in world space with its parent.

## How reconstruction works

1. Build a bipartite graph from material side and bounded XY travel. Require a perfect matching. Remove each chosen edge in turn and refuse the case if a complete alternative remains.
2. Fit each aligned scalar using all states and a centered pseudoinverse. Propagate the measurement bound through the absolute row sums of the inverse. Require a unique grid slope in every interval. Intersect the feasible offset intervals and require a unique grid intercept. Check residuals against every input. This sufficient uniqueness test can reject some solvable cases.
3. Infer attachment from top elevation and radial containment. Convert attached centers to local offsets. Merge reflected subtrees only when every observed state agrees, including child motion. Prefer both reflections, then X, then Y. This is one canonical description of the observed symmetry.
4. Lower the aligned local tracks through Gen-36, refuse any omitted measurements, validate all probe edits and compare reconstructed absolute walls to the observations. A missing wall, inconsistent driver response, ambiguous assignment, ambiguous parent or unsupported geometry requires review.

## Evaluation design

Split by the combination of outer reflection, child type and middle cut before choosing dimensions. Training and evaluation use four different combinations each. Component types and the coefficient grid overlap. Half of each partition adds a second independent boss group. Each design has six drivers, its original state and twelve single-driver probes. Shuffle each wall table and perturb all five scalar measurements independently by uniform noise within ±0.001 mm. Preserve exact driver values and material side.

Evaluate three unseen combinations of changes per test design, including larger shifts than the fitting probes. Compare the largest absolute scalar error after one-to-one wall matching. The frozen baseline copies all original reconstructed walls. Unrestricted least squares uses the same matching and drivers without grid snapping. Five adverse cases per design remove a wall, allow competing assignments, introduce an inconsistent diameter, remove driver variation or underestimate travel.

The native subset uses exact synthetic STEP exports built independently from the target graph at every probe. The solver sees only the files and driver table. FreeCAD and CadQuery rebuild its proposed graph and three unseen edits. Reopen the resulting STEP states, check solid agreement with the target construction and measure the cylindrical walls again. This checks a narrow family with controlled registration. Scans, changing topology, arbitrary sketches and arbitrary attachment planes remain open.

## Procedural results

There were 288 training designs with 3,744 noisy states and 72 test designs with 936 noisy states. These are generated examples. No neural weights were fitted on this partition in this study. The test reconstructions contained 108 attached groups and 144 mirrored groups.

| Method | All measured wall scalars within ±0.001 mm | Within ±0.01 mm |
|---|---:|---:|
| Frozen walls | 0 / 216 | 0 / 216 |
| Unrestricted least squares | 18 / 216 | 195 / 216 |
| Bounded grid recovery | 216 / 216 | 216 / 216 |

Maximum held-out scalar error was 0.01202 mm for unrestricted least squares and zero for bounded recovery on this exact generator. All 360 adverse cases were refused. The grid prior matches the generator by construction. Evaluate other coefficient families and measurement errors independently before extending these results to real parts.

Run the following check before reusing the generated examples.

```sh
"$p" -m cadbench.mechanical41_study --output "$d" --verify-only
```

The Python entry point `mechanical41_study.verified(root)` takes a Path and returns the training rows and audit counts. It regenerates both partitions, checks their digests, rejects repeated nominal stock and wall signatures, replays stored measurement fits and checks local hashes for native inputs and artifacts. Use trusted local summaries. This consistency check does not reopen the geometry or authenticate files against an external authority. Keep the test designs out of training and keep all data and derivatives private.

The native check used four training and four test designs. It reconstructed eight editable proposals from 104 STEP inputs. All 32 reopened output states matched the target solid comparison and the 0.00001 mm circular-wall check. The largest reported wall difference was zero at the measurement precision of these generated cases. The same CAD kernel family produced both the synthetic references and the exports. This checks reconstruction and replay consistency without independent physical metrology.
