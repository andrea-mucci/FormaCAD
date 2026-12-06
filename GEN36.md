# FormaCAD Gen-36 · Recovering relationships and checking edits

[Channel editing and training](EDIT36.md) · [Native execution](GEN34.md) · [Planning](GEN35.md) · [Roadmap](ROADMAP34.md)

Gen-36 adds two experiments. One recovers editable dimensions from aligned feature measurements across controlled changes. The other improves short English editing requests on fluted shapes. They use separate checkpoints. The geometry editor retains the Gen-35 reconstruction weights. Real mesh training stays in a separate local study with its own license and provenance records.

## Reproduce a parametric design

Use a fresh output directory, the Gen-34 Linux CAD runtimes and the CPU environment. Leave all generated files under ignored runs directories. Review measurements, excluded observations and the proposed request before export.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
d=runs/demo36
"$p" -m cadbench.study36 --output "$d" --live 16 --jobs 3
"$p" -m cadbench.audit36 "$d"
"$p" -m cadbench.recover36 "$d/example.json" --model "$d/36.pt" --output "$d/proposal"
# Inspect proposal/review.json and proposal/request.json before continuing.
printf '%s\n' '{"locked":["thickness"],"steps":[{"width":201},{"gauge":7},"undo",{"slope":16}]}' > "$d/edits.json"
"$p" -m cadbench.revise36 "$d/proposal/request.json" "$d/edits.json" --output "$d/revised"
```

Omit the model argument for the recommended deterministic solver. Without a live count the study skips native execution. The audit regenerates split membership, checks unique targets, verifies checkpoint lineage and hashes native artifacts against local traces. It checks consistency within a trusted directory. Rebuild to repeat geometry measurements.

The final editable FreeCAD document, CadQuery program and STEP files are in the accepted native directory under revised/build. Only use a revision with current.json. History records the timeline, every distinct snapshot and the export order. Undo selects the preceding snapshot. Earlier branches remain available for inspection. Each distinct state is rebuilt relative to the selected final state, including abandoned branches. This is application history, independent of a GUI undo stack. The native compiler allows 16 additional states. A failed replay leaves the input untouched.

Locks apply to each step and to cumulative changes. Use an independent or derived name, or a measured field such as `@f0_x`. For child features that field is relative to the parent. A local lock can therefore move in world space with the parent. A lock covers just the named scalar. Review all critical dimensions, clearances and placements separately.

## Measurement contract

Use the generated example as the input schema. Supply ordered feature groups with known kind, mirror and optional parent, plus an optional known plate finish. Each state gives all independent parameters and aligned scalar fields named by zero-based feature index, such as f0_x, f0_y, f0_diameter, f0_angle and f0_tilt. Use millimetres and degrees. Give signed centres for one representative before reflection. Child offsets are local. Keep group identities, units, axes and parameter names consistent across observations. Row zero is the trusted original.

For each field, fit a linear response to changes from the original. Test each possible single omitted probe. Require full rank, bounded conditioning, redundant evidence, a unique response within tolerance and replay of the final bindings. The CLI uses an absolute residual tolerance of 1e-7. Insufficient independent variation, conflicting evidence and many ordinary noisy scans require better measurements. An accepted exclusion is a hypothesis for review. Systematic errors can still fit. Constant measurements become independent constants or zero coordinates. Equivalent expressions can flatten intermediate links and replace edge references with centre coordinates. Preserve the original history separately.

A 769-parameter network ranks omissions using retained and omitted residuals, coefficient magnitude and conditioning. It learns which measurement to question. Least squares computes the coefficients. Replay can replace the first choice with a consistent fit or refuse reconstruction. A review failure requires additional observations or corrected inputs. The current method assumes aligned features and known drivers. Arbitrary attachment planes, feature identity, parent selection, sketch constraint discovery and reconstruction from a single mesh remain open.

## Dataset and fitting

Generate 512 distinct training designs in eight feature combinations and 96 in four other combinations. Each has a trusted original and 16 simulated parameter perturbations. The 10,336 states include 8,704 training states. The generator checks base graphs. Most probe measurements come directly from source relationships. Only the native subset below underwent CAD execution. Perturb at most one reading per field, sometimes by as little as 0.001 in evaluation. Training uses 2,469 corrupted field tracks and their known omission labels. Evaluation has 516 corrupted tracks. Feature types and affine rules overlap between splits.

Fit three CPU seeds from scratch with AdamW, learning rate 0.006, 35 epochs and batches of 128 tracks. The network scores all 16 candidates for a track and trains with cross entropy. No target graph, family label or fault index enters inference. The deterministic control minimizes the largest retained residual over the same candidates.

| Held-out synthetic metric | Fixed | Seed 36 | Seed 37 | Seed 38 |
|---|---:|---:|---:|---:|
| Correct designs without fallback | 96 | 96 | 94 | 94 |
| Fields requiring fallback | 0 | 0 | 2 | 2 |
| Correct after replay | 96 | 96 | 96 | 96 |
| Correct new edit responses | 288 | 288 | 288 | 288 |
| Exact snapshot reversals | 288 | 288 | 288 | 288 |

Every method located all injected errors after replay, blocked all 96 indirect lock violations, and refused both insufficient evidence and conflicting readings on every design. Correctness here compares measured fields at the original and three unseen changes. All candidates are computed even for the first-choice metric. The learned ranker has no demonstrated advantage over the fixed solver.

### Native checks

Use seed 36 on the first 16 examples in each split. Start at an edited width. Rebuild the reverse edit and two further changes, including gauge, placement and applicable slope dependencies. The Gen-34 worker checks generated source, constraints on emitted sketches, reopened solids and agreement between CAD backends. Separately compare each exported STEP solid against the **original** source graph's workplane construction, including Boolean differences. Both backends share OCCT. All 32 designs passed all four states, including 64 held-out states. The measured relative Boolean difference was zero throughout. The audit checked 256 native artifact hashes.

For a retrospective check, first generate the [Gen-35 native corpus](GEN35.md), then run the following command.

```sh
"$p" -m cadbench.transfer36 --native runs/demo35/native --model "$d/36.pt" --output "$d/transfer.json"
```

All ten valid earlier held-out designs needed more observations when supplied only their original and two edits. With 16 additional simulated probes per original, the recovered workplane solids matched 30/30 archived STEP states. This measures transfer with extra information. The source graphs supplied the simulated measurements.

### Curved STEP measurements

For an advisory cross-check, run the following command on a single-solid STEP file.

```sh
"$p" -m cadbench.measure36 "$d/revised/build/attempt-1/native/part.step" --output "$d/measure"
```

The read-only worker compares default CadQuery mass properties, adaptive OCCT integration at two tolerances and signed triangle volume and area. The report records disagreement relative to the finer integral. Keep the source and measurement report together. A small spread cannot establish shape equality, topology, provenance or editability. Investigate large discrepancies before rejecting curved sources on scalar measurements alone.

### Regressions and release decision

Gen-34 again passed 18 native fixtures and 90 states. Both Gen-35 planners handled all 29 live tasks, including 20 accepted bundles, two necessary questions and seven stops per policy. The guarded simulations passed 1,200 jobs per seed and all 2,016 tool combinations, including the 58 recoverable outage cases. The seed-35 unguarded first choice still missed one simulated case.

Keep deterministic recovery as the default. Use the adapted language heads with review. Next, collect real paired edits with independently varied dimensions, train frame and parent selection, and evaluate partial or noisy observations with explicit uncertainty. Expand independent human wording and creator-held-out organic examples before broadening automatic approval. Keep source inventories, human instructions, generated observations, weights, artifacts and real evaluations private.
