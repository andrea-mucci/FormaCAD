# Reconstruct a registered part and inspect connected channels

[Gen-42 overview](GEN42.md) · [Shared training](SHARED42.md) · [Faceted fitting](PRECISION42.md) · [Drawing format](INDUSTRIAL41.md)

Use this workflow for the existing fluted family with one to three equal upper openings. The first channels in recipe order can be through channels. The others have a common floor elevation. The base is horizontal at Z zero. All observations must share the original axes, origin and millimetre scale. For a trusted registered STEP input use [direct section recovery](INDUSTRIAL41.md). Keep files, weights, drawings and diagnostic outputs local. Use isolated workers for untrusted CAD.

## From a capture to a review draft

Use a trusted Gen-42 direct or feedback checkpoint. A capture is a NumPy archive with oriented point samples `points_mm` and `normals`, each N by 3, a three-element `center_mm`, scalar `pitch_mm`, and `depth_mm` and Boolean `mask` arrays of shape 3 by 64 by 64. Follow the repository depth renderer convention. For view axis i, each depth is the foremost coordinate relative to the frame center on i. Columns advance along (i+1) modulo 3, rows along (i+2) modulo 3. The center lies between pixels 31 and 32. Missing rays must have false masks. All three views are required.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m cadbench.reconstruct42 --weights "$WEIGHTS" --observations "$CAPTURE" \
  --surface smooth --drawing "$DRAWING" --channels "$CHANNELS" --output runs/review42
```

Choose the observation model from the provenance of the input. Use `smooth` for observations of smooth lofts. Use `faceted` specifically for the known Gen-28 triangulation. Do not choose by measuring against the test target. Both methods start from a neural draft. Numerical optimization then changes the parameters and can change the discrete layout. The two drawing arguments are optional, independent checks applied after fitting. Omitting one leaves its requirements unchecked.

The smooth solver screens lobe counts and twist starts using side rays. It interpolates the complex rotation, scaling and lateral offset along height. It then fits radial distances to the periodic cubic outer profile with a robust loss. In that moving frame it approximates the bores as circles. It uses the top silhouette to estimate count and radius bounds, measures wall samples, and ranks through counts by conflicts with floor, deep wall and empty ray evidence. It estimates floor height from upward points and interior ray returns. Without a visible floor it uses a marked placeholder of 20% of height. A hidden required floor triggers a question. Confirm the floor independently before any edit that would expose a placeholder. Tessellation, occlusion, measurement noise and a wrong family can bias all estimates.

Both routes export smooth STEP, reopen it and test transfer against the fitted recipe at 0.01 mm. They also trace paired channels. A disagreement between the fitted counts and the neural section evidence triggers review questions. Questions are heuristics. Their absence gives no calibrated accuracy guarantee.

* Exit 0 retains a review draft, editable recipe and report. Inspect the assumptions and any omitted dimensions.
* Exit 2 retains diagnostics only. Review the questions, transfer result and drawing checks in `review.json`. Supply additional measurements or correct the input before retrying in a fresh directory.
* Invalid input or construction failure may stop before a report exists.

## Apply independent measurements

Add `--locks "$LOCKS"` to supply measured values before rebuilding. For example, the following file fixes two external spans and the common opening width.

```json
{"values_mm":{"span_x":72.8,"span_y":57.2,"top_width_x":9.5},"tolerance_mm":0.01}
```

The [dimension solver](PRECISION40.md) also accepts height and floor_z. It rescales the recipe, checks each supplied value on the reopened STEP and stops if any lock fails. The report preserves the unconstrained estimate. Locks do not clear questions or replace independent checks. Changing an external span can move other features. Inspect those effects separately.

For an exploratory sensitivity study, run the command below after the smooth comparison. It supplies nominal X and Y spans, upper opening X width and any shared floor elevation rounded to 0.01 mm. These are simulated additional measurements. Height, individual positions and five intermediate section profiles are withheld. The additional section score requires all paired limits and compares 2,048 and 2,304 samples per loop bidirectionally. These samples can miss local defects between sections.

```sh
"$p" -m cadbench.metrology42 --study runs/surfaces42 --output runs/measured42
```

## Pair each inlet with its outlet or floor

The channel drawing is separate from the [box, opening and web drawing](INDUSTRIAL41.md). Every passage needs a row. Each row has nonempty inclusive limits on at least one upper and one terminal quantity. Allowed quantities are x, y, z, width_x and width_y. Positions are bounding-box centers. Use `bottom` for a through outlet and `floor` for a blind end.

```json
{
  "guard_mm": 0.005,
  "channels": [
    {"top": {"x": [-0.02, 0.02], "width_x": [7.98, 8.02]},
     "end": "floor", "terminal": {"z": [9.95, 10.05]}}
  ]
}
```

```sh
"$p" -m cadbench.channel42 --step "$STEP" --drawing "$CHANNELS" --output channels.json
```

The inspector follows shared STEP edges across adjacent nonplanar wall faces. Each connected wall must link exactly one upper opening to one bottom opening or horizontal floor, apart from the exterior. It rejects unsupported branching and split layouts. It searches for a one-to-one assignment satisfying every requested pair. Removing each selected edge in turn tests uniqueness. Ambiguous assignments are held. Every requested dimension must also clear both limits by the supplied nonnegative guard. This is a user-selected margin in mm. It does not estimate measurement uncertainty. Exit 0 means the specified pair checks passed. A failed check returns 2. Invalid geometry or input can raise an error.

Endpoint checks do not establish clearance along a curved path, minimum 3D wall thickness, pressure integrity or process capability. Compare against the original engineering drawing and inspect physical samples.

## Reproduce the experiments

Use fresh local destinations. The shared study directory contains matched direct and feedback checkpoints. The frozen editor for the smooth comparison is the first Gen-41 metric checkpoint.

```sh
"$p" -m cadbench.profile41_eval --start 11700000 --count 24 --output runs/profiles42
"$p" -m cadbench.inspect41_eval --study runs/profiles42 --output runs/inspection42
"$p" -m cadbench.channel42_eval --study runs/profiles42 --output runs/links42.json
"$p" -m cadbench.surface42_eval --editor "$GEN41_EDITOR" --count 18 --output runs/surfaces42
"$p" -m cadbench.reconstruct42_eval --study "$STUDY" --count 12 --output runs/transfer42
```

The paired drawing study swaps each possible pair of terminals, holding every independent opening limit fixed. The guard control deliberately exceeds every available margin. The smooth study uses a separate sequence starting at 12700000. It exports and reopens STEP, tessellates it independently, subsamples oriented points, perturbs their positions and adds 0.10 mm Gaussian depth noise. Both solvers receive the same frozen draft. The shared study uses a separate sequence starting at 12300000 with the original generator triangulation. Both conditions include degraded points. Only the noisy condition adds depth noise. Each study counts failed attempts. Diagnostic STEP files include held proposals and stay private. The joint count requires transfer, matching layout, all selected dimensions and paired endpoint limits. Report review coverage separately. These are simulated registered observations with exact masks and normals.

## Observed procedural results

All six historical and 24 fresh registered STEP solids passed recovery and a 10% height edit at 0.01 mm. The maximum sampled section deviation across the fresh original and edited solids was below 0.00136 mm. All 30 drawings matched their actual channel connections. The larger guard held all 30. Independent endpoint checks accepted all 40 crossed drawings. Tracing connections rejected all 40.

With noisy observations from independently tessellated STEP, the observation model mattered. Both fits used the same initial editor. The table includes held diagnostic proposals.

| Solver on 18 smooth sources | Layout matched | Within 0.01 mm | Within 0.10 mm | Within 0.50 mm | No solver questions |
|---|---:|---:|---:|---:|---:|
| Faceted | 14 | 0 | 3 | 7 | 4 |
| Smooth | 18 | 0 | 2 | 18 | 12 |

All 36 exports preserved their proposed dimensions and connections at 0.01 mm. Only one of the twelve smooth proposals without questions met the independent 0.10 mm target. Treat a lack of questions as permission to inspect a draft. It cannot establish a tolerance.

### Effect of supplied dimensions

After observing span errors, we replayed the same 18 smooth cases with the simulated measurements described above. This is an exploratory comparison on known cases.

| Required checks | Within 0.01 mm | Within 0.10 mm | Within 0.50 mm |
|---|---:|---:|---:|
| Smooth estimate, dimensions and paired endpoints | 0 | 2 | 18 |
| With measurements, dimensions and paired endpoints | 2 | 18 | 18 |
| Smooth estimate, also checking five sections | 0 | 2 | 18 |
| With measurements, also checking five sections | 0 | 14 | 18 |

The measurements corrected overall size. Four designs still exceeded the 0.10 mm limit between the measured features. Request an independent intermediate section when the interior profile is critical. A new cohort and real measurement uncertainty are needed before relying on these rates.

### Fresh shared editor and STEP replay

On twelve further designs from the original faceted generator, the first matched direct and feedback checkpoints each produced twelve clean-depth and twelve noisy-depth drafts. No raw draft satisfied every selected dimension within 0.50 mm. All 96 STEP exports across raw and fitted stages preserved their own recipe checks at 0.01 mm.

Both initializations gave the same fitted pass counts. All twelve clean-depth fits passed at 0.01 mm. With noisy depth, one passed at 0.01 mm, seven at 0.10 mm and twelve at 0.50 mm. Ten clean and nine noisy fits per arm had no pending questions. Only six of the nine noisy fits without questions met 0.10 mm. On this sample, better neural overlap did not increase the number meeting the final dimensional limits after numerical optimization.
