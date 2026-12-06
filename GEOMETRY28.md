# Curved reconstruction and protected openings

Gen-28 keeps every checked Gen-27 candidate. It can add one editable surface loft and change the selection when the predicted material and opening evidence support it. The selector receives no reference geometry. Every result requires review.

## Constructing a curved alternative

1. Start with a registered 64³ field in Z, X, Y order. Smooth it with a Gaussian of width 0.7 cells. At the 0.5 cutoff, retain the largest face-connected region. Decline the loft if discarded material exceeds 8% or the retained region encloses a sealed cavity.
2. Crop empty end planes without changing their coordinates. Use the [Gen-27 section compression](GEOMETRY27.md) to choose up to twelve height bands and a representative plane for each. Reject a compressed stack whose estimated tunnel count differs from the full retained mask.
3. On each representative plane interpolate scores onto 128 × 128 sample centres. Keep parent values on the correct side of the cutoff for the retained mask. For each locally refined parent, average the two child heights, subtract the four-position mean and add half the resulting XY differences to the interpolated values. Elsewhere the contour uses interpolation alone. This uses sparse local evidence. The full object has no dense 128³ observation grid.
4. Reflect the material score across 0.5 at clipped frame edges. Trace the half-material contour and simplify each loop to at most 40 vertices. Check section counts and nesting. If a plane fails, reduce the child difference weight from one half to one eighth on that plane. If it still fails, keep those continuous distances from the threshold with a 0.01 minimum and force each child onto its parent’s side of the cutoff. Reject the loft if that final contour also fails. The decision records which method supplied each accepted profile. These retries each affect one plane and allow only one CAD build.
5. Build [periodic cubic walls](LOFT26.md) between compatible sections. Changes in section structure can create separate loft runs with ledges at their joins. Validate fusion, reopen STEP, compare genus and volume, inspect the tessellation and check three sections per band. On the reopened 64³ raster also require the representative regions, holes and their contacts to correspond to the input stack. Publish the curved recipe only after these checks.
6. Gen-28 recipes opt into a single remeshing retry. First use the legacy relative deflection of 0.01 and angular limit of 0.13 radians. If edge pairing or edge collapse fails, discard the cached triangulation and remesh the same reopened STEP faces at a fixed **0.01 mm** linear deflection and the same angular limit. Read the OCCT triangles directly with their face locations and orientations. Both attempts apply the same endpoint tolerance and require each directed edge exactly once with its reverse present. The volume, genus, section and contact checks still apply. The recipe records the policy and the checks record the accepted mode. Earlier recipes retain their original relative-only behavior.
7. The optional loft runs in an isolated CAD process by default, with 75 seconds for that attempt. The final Gen-28 benchmark allows 240 seconds for the full isolated construction and mesh checks, including the optional retry. A timeout or geometric rejection leaves the previous alternatives available. CPU load and CAD versions can affect which attempts finish.

## Protecting local features during selection

For every third plane from index one on all three axes, count separate material regions and enclosed openings at cutoffs 0.40 and 0.60. A probe requires one-to-one spatial correspondence between the two masks and at least two material regions or one enclosed opening. Use the higher cutoff for material cores and the lower cutoff for opening cores. Store each probe as axis, plane index and type (0 for material, 1 for openings). Axes 0, 1 and 2 denote Z, X and Y.

A reopened candidate passes a probe when its regions or openings match those cores one-to-one and cover at least half of each core in the same location. It must retain **every** probe passed by the previous selection to replace it. Matching the same number of probes in other locations is insufficient.

The ranking combines predicted volume overlap with the following fixed additions.

| Contribution | Weight |
| --- | ---: |
| Gen-27 section count support | 0.025 |
| Fraction of five tunnel estimates matching the candidate | 0.015 |
| Fraction of protected probes passed, zero when none qualify | 0.025 |
| Small preference for the new curved alternative | 0.003 |

Scores can exceed one. They order eligible candidates within a single case.

- A replacement may lose at most 0.003 predicted overlap. Changing the previous genus additionally requires all five tunnel estimates to agree with the replacement and no overlap loss.
- Keep the previous selection on a score tie or if its ranking fails. If there was no previous selection, accept only a checked new loft that passes all available protected probes and matches at least four tunnel estimates. Otherwise request more observations.
- The volume-only comparison ignores these restrictions. The topology warning covers missing or inconsistent tunnel estimates, disagreement among CAD alternatives, missing selected evidence or a failed protected probe.

Even unanimous thresholds can share the same error. A thin opening may disappear before probe construction. Successful checks cannot certify wall thickness, connectivity between sampled planes or manufacturability.

## Replay and inspection

Run in the project Python environment using fresh destinations. The first command rebuilds a curved candidate where one was published. Substitute its recipe path. Editing the recipe requires reviewing the resulting shape again.

```sh
umask 077
python -m cadbench.loft26 runs/example/curved/recipe.json --output runs/rebuilt
python -m cadbench.view28 --root runs/demo28 --output runs/examples28.html
python -m unittest tests.test_geometry28 tests.test_view28
```

The offline viewer accepts the four synthetic benchmark examples only. Rotate the solids together or inspect horizontal sections at matching heights. Choose a different candidate in the right panel to compare its eligibility, protected checks and tunnel estimates. Displayed reference overlap comes from evaluation after selection.
