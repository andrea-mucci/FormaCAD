# Reconstruct and review one edit

Use this command for upright, approximately axis-aligned stock in one registered metric camera frame. It needs six depth images and a typed change. No checkpoint, family label, source program, target dimensions or supplied surface normals are required. It never approves a design.

Supported hypotheses are a box or cylinder with one centered plain bore, the same stock with two or three separate circular cuts including optional counterbores, or a solid circular pedestal with two coaxial tiers. Cuts start at the top. A single bore is assumed centered. Multiple cuts are independent even when they look equal. The recovered midpoint stays fixed. Unknown interior structure, design intent, material, tolerances and manufacturing history cannot be inferred from exterior agreement.

## Inputs

Use a private directory outside version control. The [reader](formacad/data/camera.py) accepts numeric NPZ arrays. Supply a three-element world midpoint `center_mm` for the camera and scalar `pitch_mm`. Supply Boolean `mask` and `negative_mask` and finite `depth_mm` and `negative_depth_mm`, each shaped (3,64,64). The planes look along the X, Y and Z axes from their positive or negative sides. Both sides use the same coordinates. Depth is the signed coordinate relative to the camera center along the corresponding positive axis. Set missed depths to zero. Column and row coordinates are respectively Y/Z, Z/X and X/Y, increasing with index and centered at 31.5 pixels. Calibration and registration are caller responsibilities. Confirm that both exterior ends are visible. Partial end loss fooled the height estimator in 18 stress cases even with side views available.

Use a signed delta in mm. Width is the outside diameter on round stock. Height changes propagate through cuts and preserve independent blind depths. The pedestal preserves its lower tier height on an overall height edit. Its other fields are `upper_diameter` and `lower_height`. Box length and single-cut diameter or blind depth can also be changed. For individual compound cut fields use the separate typed edit service after reviewing the fitted program.

```sh
umask 077
cd "${PROJECT:?}"
printf '%s\n' '{"field":"height","delta_mm":1.25}' > "${PRIVATE:?}/change.json"
python -m formacad reconstruct "$PRIVATE/views.npz" "$PRIVATE/change.json" "$PRIVATE/first"
```

Inspect `first/review/preview.json` privately. Check both programs, orientation, the requested change, linked fields and independent dimensions. Stop on missing or uncertain features. For a reviewed export only, create a separate reply containing the exact current digest.

```json
{"preview_sha256":"replace with reviewed digest","export_for_review":true}
```

```sh
python -m formacad reconstruct "$PRIVATE/views.npz" "$PRIVATE/change.json" "$PRIVATE/second" --reply "$PRIVATE/reply.json"
```

The command recomputes the preview. It binds the selected camera arrays, request, fit and edit to the reply. It publishes both source and proposed programs, STEP files and reopen reports under `second/review` only after both checks pass. Always choose fresh output directories. A digest checks consistency. It cannot authenticate an operator or verify a measurement.

## How the decision works

The [end-plane measurement](HEIGHT_STUDY.md) must succeed and agree with the family estimate within 0.5 mm. Its separation sets overall height. The [stock fit](formacad/solvers/route_stock.py) checks side and end evidence, measures openings and fits independent cut profiles. It permits sparse wall returns near a through rim. The pedestal fit uses the rear disk and two upper levels. Each candidate is rebuilt with OCCT, projected back into the camera and screened separately in every view. At least 74% of the union of observed and rendered pixels must agree in depth within the larger of 1 mm and one pixel pitch. For pedestals an additional local screen checks planar patches away from tier edges. A return more than 1.2 mm from its level or a connected gap of at least seven pixels triggers refusal. Exactly one candidate must survive. These are engineering screens with no calibrated safety guarantee.

The [held-out opening challenge](GEN53.md) missed six small through holes. A sealed cavity can produce exactly the same camera input as a solid. If internal structure matters and independent evidence is unavailable, stop.

When a fit fails, inspect the part, obtain better views or provide an independently checked program through the existing review interface. Do not treat an accepted draft as evidence of a solid interior. Physical validation and operator review remain necessary.
