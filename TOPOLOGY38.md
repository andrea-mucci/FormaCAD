# Topology checks for editable reconstruction

This experimental converter takes one registered 32³ or 64³ occupancy archive from the [Gen-37 field](FIELD37.md) or the Gen-38 fusion model. It can return a [faceted cage](ORGANIC37.md) with height, waist, taper and twist controls. Review the decision before editing. The confidence checks refer to model scores. They cannot establish the original design intent or guarantee printability.

```sh
umask 077
p=.venv/bin/python
"$p" -m cadbench.topology38 "$FIELD" --output runs/review38
cat runs/review38/decision.json
```

On abstention the output contains only the decision. If the scales disagree, ask the designer how many independent through tunnels the part should have. Count a simple through bore as one and a blind pocket as zero. If the designer confirms two, for example, rerun with a fresh directory and the explicit constraint. If none of the observed candidates can meet that count, collect another view or a section. Keep reference answers out of autonomous evaluation.

```sh
"$p" -m cadbench.topology38 "$FIELD" --tunnels 2 --output runs/confirmed38
"$p" -m cadbench.organic37 runs/confirmed38/recipe.json --height 1.1 --output runs/taller38
```

## Decision procedure

1. Threshold the probabilities at 0.5. Find the largest face-connected material component. Use 26-neighbour connectivity for exterior air. Only remove isolated material and fill sealed bubbles if the combined affected volume is at most 1% of the main component. Decline when any removed island reaches 0.9 occupancy or a filled bubble reaches 0.1 or below. These limits apply independently before smoothing and at each scale.
2. Smooth at Gaussian widths of 0.45, 0.75 and 1.05 native cells with nearest boundary extension. Extract each surviving 0.5 surface in physical coordinates, padding the exterior with air. Require one closed, oriented triangular manifold. Infer its tunnel count from the Euler characteristic.
3. Require at least two scales to support a count. An explicit designer count can select a single supported scale. Only in that mode, also try the unsmoothed field at 0.5 and each smoothed field at 0.4 and 0.6. The latter levels are mapped to 0.5 by linear interpolation on either side, fixing the endpoints, before per-scale cleanup. Rank matching candidates by overlap with the original thresholded field. Try them in order until one passes all checks. No reference shape enters selection.
4. Require at least 85% cell IoU against the raw thresholded field at the filtered mask and again on a raster of the reopened STEP. Preserve eroded cores of strong material and air. In each axis projection, also preserve empty rays through the eroded interiors of enclosed silhouette openings when every cell along the ray scores at most 0.1. Erosion here removes one face-neighbour layer.
5. Retain the [Gen-37 reduction and OCCT checks](ORGANIC37.md), including tunnel count, volume tolerance, self-intersection checks and STEP replay. Write the recipe and STEP together only after verification.

A count can agree across scales and still be wrong. Small or oblique openings, thin walls, ambiguous diagonal contacts and features between cell centres remain vulnerable. A silhouette opening need not imply a handle in 3D. The checks do not establish a minimum wall thickness or support multiple bodies and closed internal shells. A disagreement or an unsafe CAD conversion can legitimately reduce coverage.

## Reproduce the checks

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
"$p" -m unittest discover -s tests -p test_topology38.py
"$p" -m cadbench.topology38_probe --output runs/topology38-probe
"$p" -m cadbench.topology38_benchmark --root "$RELEASE" --fields "$CONDITION" \
    --output runs/topology38-paired
```

The controlled probe constructs three lobed solids with zero, one and two axial bores. Each appears clean, with a weak isolated island and with a weak sealed bubble. All are constructed probability fields. No model is evaluated in this probe. At the fixed 384-face budget, the earlier converter returned 2 of 9 cases. The multiscale converter returned all 9. Every return matched the constructed tunnel count and passed the height edit and reset. The three base shapes and controlled defects make this a regression test with limited scope.

The paired benchmark reruns both converters on exactly the same fields for one release and capture condition. Use the case directory layout from Gen-37 replay, including its manifest and per-case project identities, or supply a normalized mesh hash in each Gen-38 case's `mesh.txt`. Keep each condition and checkpoint separate. The runner validates mesh correspondence. The training pipeline remains responsible for split protection and source permissions. Report repeated capture conditions separately from independent project counts.

For a separate diagnostic, add `--oracle` and choose a fresh output directory. This deliberately supplies the reference tunnel count as a simulated perfect answer for every case. It measures the converter’s ability to satisfy that extra constraint. Never pool it with autonomous predictions or treat it as human feedback.

Both methods use the default 768-face budget. The runner scores reopened STEP against the source with the [Gen-33 metrics](FIDELITY33.md), including overlap on 96 × 96 scanlines. It also attempts a 10% height edit and a reset on every return. Count abstentions as zero for all-attempt overlap and report coverage, matched genus and edit success alongside conditional overlap. Keep the field archives, decisions, CAD files, source evidence and per-case results private.
