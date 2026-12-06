# Editable planar profiles

Use this fallback when the part has two parallel end faces and the same outline throughout its thickness. The outline can be concave and can enclose up to 15 through-holes. The recipe uses editable polygon vertices, so curved boundaries and circular holes are approximations. Check small openings and dimensions before fabrication.

## Recover and edit a profile

Use the [project environment](GEN28.md) and a fresh output directory. This example creates a tilted scalloped plate with three holes and recovers it from 2,048 oriented points and three registered depth views. The same command accepts a millimetre STL or triangulated OBJ. See the [Gen-31 guide](GEN31.md) for the full pipeline.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/profile-demo31
mkdir -p "$d"
python -c 'import numpy as np, sys; from cadbench.profile31_eval import plate, targets; np.savez(sys.argv[1], **targets(plate(3)[0])[1])' "$d/input.npz"
python -m cadbench.generate31 recover "$d/input.npz" --output "$d/fit"
cat "$d/fit/decision.json"
```

When the decision names `profile`, the recipe contains a local origin in millimetres and three orthonormal world-space axes stored as rows. The exterior and every hole use counterclockwise local XY vertices. Increasing `height_mm` moves the upper face along the third axis and preserves the lower plane and openings. For example, increase thickness by 20% and rebuild a checked STEP solid.

```sh
python -c 'import json, sys; r=json.load(open(sys.argv[1])); r["height_mm"]*=1.2; print(json.dumps(r))' "$d/fit/recipe.json" > "$d/edited.json"
python -m cadbench.generate31 rebuild "$d/edited.json" "$d/edited.step"
```

## How recovery works

1. Rank candidate end-plane directions using binned normal votes. With the optional [segmentation checkpoint](SEGMENT31.md), each vote and its contribution to the refined direction receive weight 0.1 plus the predicted planar probability. At least 99% of samples must agree with the caps or perpendicular walls.
2. Project wall observations into the cap frame. Each outward normal determines the local boundary tangent. A minimum-cost assignment over the nearest candidate edges gives each point one predecessor and one successor. Long edges, tangent disagreement and backward links cost more. This produces cycles without knowing the number of holes.
3. Intersect tangents at sharp turns, simplify each cycle and check crossings and containment. Reject fragmented or nested profiles that cannot be expressed as one exterior with disjoint openings.
4. Extrude the wires and verify a single valid solid, its volume and its tunnel count after STEP reimport. Apply the Gen-29 bidirectional surface screen and require at least 90% coverage each way. Check at least 90% normal agreement against a denser 131,072-sample surface to distinguish opposite faces of thin walls.
5. The combined recovery command also checks all three registered views. A silhouette or depth mismatch can veto a candidate. Small or hidden openings can still escape this check.

The method needs observations around the whole perimeter. Missing walls, touching contours, bevels and blind pockets can cause rejection or a wrong outline. A successful rebuild verifies the inferred geometry. It cannot recover the author's original constraints.

## Reproduce the synthetic comparison

```sh
python -m cadbench.profile31_eval --output "$d/scores.json"
# Optional comparison with a locally trained segmentation checkpoint
python -m cadbench.profile31_eval --segment "$SEGMENT" --output "$d/weighted.json"
```

The benchmark starts at Gen-31 recovery with no incumbent. It creates 20 independently tilted and translated scalloped prisms with three to six lobes and zero to four circular through-holes. Four separate controls have blind pockets, which a single extrusion cannot represent. Source triangles are used to create observations and score volume overlap on 96 scanlines per axis. Recovery receives only observations. Every accepted profile is rebuilt at 120% thickness and checked for unchanged tunnel count and proportional volume. All-case overlap counts missing profiles as zero. Returns from another family are counted separately.

### Results

| Cap vote | Before view checks | Returned | Correct tunnel count | Verified thickness edits | Mean volume overlap |
|---|---:|---:|---:|---:|---:|
| [Geometry only](results/gen31/profile.json) | 20/20 | 20/20 | 20/20 | 20/20 | 99.849% |
| [Learned weights](results/gen31/profile-weighted.json) | 20/20 | 20/20 | 20/20 | 20/20 | 99.849% |

The registered views accepted every supported plate. The two fits differ by less than 0.001 percentage points of mean overlap. Geometry alone is sufficient on these clean, fully sampled examples. The comparison measures the new fallback in isolation and does not establish a gain over the complete earlier pipeline.

### Blind-pocket failure and follow-up

During development, the first of the four blind-pocket controls exposed an error. The profile fit extended a pocket through the plate. The registered views vetoed that fit because a new opening appeared. Recovery then returned a ribbon that omitted the pocket entirely. That ribbon passed the original surface and view checks.

The combined fallback now checks for intermediate planes. Four closely coplanar samples with parallel normals between broad opposing faces can indicate a pocket floor or step. A profile is vetoed only when the suspected floor is perpendicular to its extrusion axis. This allows parallel interior walls around through-holes. Ribbon recovery checks all qualifying directions. The intermediate-plane count includes cases in which the profile already failed and this screen prevented a ribbon attempt. Both configurations withheld all four development controls and all eight additional controls generated after the change (indices 60 through 67). These additional designs use the same generator. Noisy normals and small or hidden floors may evade the check. This check applies to the new fallback. Review previously accepted shapes separately.
