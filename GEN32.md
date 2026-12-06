# FormaCAD Gen-32

Gen-32 revisits earlier STEP proposals when their openings disagree with observations. It can also recover designs that previously produced no solid. Every output needs review. The historical gains did not carry over to the new printer collection. Keep Gen-31 available as a comparison and inspect internal features even when the screen raises no warning. Keep observations, project identifiers, recipes, weights and case reports local.

## Try a stepped design

Use the [project environment](GEN28.md) and fresh output directories. These commands generate a synthetic pocket, reconstruct it, change the first layer thickness, undo the edit and rebuild a STEP from the edited recipe.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/demo32
mkdir -p "$d"
python -c 'import sys,numpy as np; from cadbench.challenge32 import fixture; from cadbench.organic16_mesh import targets; np.savez(sys.argv[1], **targets(fixture(0)[1])[1])' "$d/input.npz"
python -m cadbench.generate32 recover "$d/input.npz" --output "$d/fit"
python -m cadbench.edit32 "$d/fit" 'increase layer 1 by 10%' --output "$d/edit"
python -m cadbench.edit32 "$d/edit" 'undo' --output "$d/restored"
python -m cadbench.generate32 rebuild "$d/edit/recipe.json" "$d/rebuilt.step"
```

The input can also be a supported closed millimetre STL or triangular OBJ. Verify scale. Recovery uses oriented surface samples and three registered depth maps. The full path adds upstream learned candidates. Set the Bash weights array using the [Gen-29 guide](GEN29.md) and supply the [Gen-30 tube checkpoint](GEN30.md).

```sh
python -m cadbench.generate32 generate "$d/input.npz" "${weights[@]}" \
  --tube "$TUBE" --curve-timeout 240 --output "$d/full"
```

Add `--segment "$SEGMENT"` to either path to weight profile and stepped plane votes. This optional classifier has 2,401 parameters. The underlying 150,312-parameter recovery stack is unchanged. The selector, solid construction and percentage editor are deterministic geometry and language routines. This release keeps the fluted transformer separate.

## Choosing a proposal

* The full path first obtains the [Gen-31](GEN31.md) decision. It preserves unflagged returns. For a warning or abstention, alternatives include planar profiles, curved ribbons, [linked regions](REGION32.md) and a three-view visual hull.
* The visual hull traces each silhouette at half-pixel boundaries, simplifies polygonal outlines, snaps near-extreme edges to the estimated bounds and intersects the three extrusions in OCCT. The recipe stores three editable sets of outer and inner loops in local millimetres. Views along X, Y and Z use YZ, ZX and XY coordinates respectively. Global axis scales act around the observed center.
* A hidden planar patch can indicate a recess that a visual hull would fill. Four coplanar samples deeper than two pixels inside every silhouette veto a new hull. When repairing an already flagged proposal, allow up to four pixels and retain an inspection warning for possible lost detail. Small, curved or sparsely sampled features can still disappear.
* Alternatives must pass bidirectional surface support and registered projection checks. Each view needs silhouette IoU of at least 0.92, mean normalized depth error at most 0.045 and at most 4% of shared pixels with error above 0.15. At least 94% of samples in each direction must meet the distance thresholds, and 80% of observed normals must agree within 60 degrees. Each specialist also applies its own construction checks.
* Rank eligible alternatives by surface error plus mean view loss. View loss adds silhouette disagreement, normalized depth error and 0.05 per changed opening, capped at three opening penalties per view. Compare the lowest loss with the incumbent. A candidate that clears the tunnel screen must improve the loss. Otherwise require more than 25% improvement. A possible hidden detail warning is applied after this comparison.
* Read `decision.json`. When a proposal replaces an incumbent, the output also keeps the earlier STEP, recipe and decision under `previous/` for direct comparison. An abstention requests more observations. A returned STEP either needs review or explicit topology inspection. The [tunnel screen](AUDIT32.md) can miss errors and raise false alarms. Equal tunnel counts cannot establish feature placement or blind pocket depth. In particular, a correction can improve the count while reducing volume overlap.

For regions, change total height or a one-based layer thickness. A layer edit moves all later boundaries together. For hulls, change X, Y or Z. Profiles and ribbons retain [Gen-31 edits](GEN31.md). Use increase or decrease and a percentage up to 50. Undo requires matching immediate history. The editor checks the reopened solid and tunnel count. Other inherited schemas can be rebuilt using their original recipe fields. A clarification response leaves the input intact.

## Benchmarks

```sh
python -m cadbench.challenge32 --output "$d/challenge"
python -m cadbench.region32_eval --output "$d/regions" --count 30 --seed 32800
python -m cadbench.benchmark32 replay --root "$RELEASE" --base "$CAD29" \
  --paired "$PAIRED31" --workers 2 --output "$d/replay"
python -m cadbench.benchmark32 fresh --root "$PRINTER_TEST" "${weights[@]}" \
  --tube "$TUBE" --curve-timeout 240 --workers 3 --output "$d/fresh"
python -m cadbench.compare32 --root "$PRINTER_TEST" --baseline "$d/fresh" \
  --weights "$SEGMENT" --output "$d/plane-comparison"
```

The [checkpoint-free challenge](results/gen32/challenge.json) returned 30 of 30 synthetic parts with matching tunnel counts and 99.994% mean volume IoU. Every 10% edit and undo passed STEP checks. Ten parts have transverse channels, ten have a rear pocket hidden from the depth cameras and ten use the stepped families. Oriented samples can reveal the hidden floors. These clean examples deliberately fit supported representations. The [separate region comparison](REGION32.md) tests rotated fixtures and includes a Gen-31 retry baseline.

Historical replay verifies the release and archived Gen-29 files, selects the stored Gen-31 geometry result and rescores both reopened solids. It checks the archived score within 0.002 IoU and requires identical tunnel agreement. Historical cases informed development. Fresh mode runs upstream inference on every eligible project. Both paths use reference meshes to produce observations and to score the selected STEP after inference. Volume IoU uses scanline integration at resolution 96. The all-project mean assigns zero to abstentions. The unflagged subset excludes inspection warnings and still needs review.

The [new collection](INTAKE32.md) separates training and evaluation by publisher. The [segmentation study](SEGMENT32.md) trains a small classifier in isolation. The final comparison holds the upstream Gen-31 proposals fixed, repeats geometry-only selection, checks its scores against the fresh run and then enables learned votes in both recovery paths. Compare actual recipes and downstream scores alongside point segmentation. All real benchmark details stay local.

Next, prioritize additional views for hidden geometry, local edits that preserve unaffected surfaces, and independent evaluation across more publishers and organic designs before increasing model size.
