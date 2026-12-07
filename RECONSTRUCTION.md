# Reconstruct and review one edit

Use this command for upright, approximately axis-aligned stock in one registered metric camera frame. It needs six depth images and a typed change. No checkpoint, family label, source program, target dimensions or supplied surface normals are required. It never approves a design.

Supported hypotheses are a box or cylinder with one centered plain bore, the same stock with two or three separate circular cuts including optional counterbores, or a solid circular pedestal with two coaxial tiers. Cuts start at the top. A single bore is assumed centered. Multiple cuts are independent even when they look equal. The recovered midpoint stays fixed. Unknown interior structure, design intent, material, tolerances and manufacturing history cannot be inferred from exterior agreement.

## Inputs

Use a private directory outside version control. The [reader](formacad/data/camera.py) accepts numeric NPZ arrays. Supply a three-element world midpoint `center_mm` for the camera and scalar `pitch_mm`. Supply Boolean `mask` and `negative_mask` and finite `depth_mm` and `negative_depth_mm`, each shaped (3,64,64). The planes look along the X, Y and Z axes from their positive or negative sides. Both sides use the same coordinates. Depth is the signed coordinate relative to the camera center along the corresponding positive axis. Set missed depths to zero. Column and row coordinates are respectively Y/Z, Z/X and X/Y, increasing with index and centered at 31.5 pixels. Calibration and registration are caller responsibilities. Confirm that both exterior ends are visible. Partial end loss fooled the original height estimator in 18 stress cases even with side views available. See the [additional visibility checks](VISIBILITY54.md) for current failures.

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

The [end-plane measurement](HEIGHT_STUDY.md) must succeed and agree with the family estimate within 0.5 mm. For both reconstruction and standalone height review, opposite masks must also share at least 80% of the larger hit count on each axis. Every side ray must fall between the fitted ends, allowing 0.15 mm in camera Z. The preview records these checks. Earlier confirmations expire. Plane separation sets overall height. The [stock fit](formacad/solvers/route_stock.py) checks side and end evidence, measures openings and fits independent cut profiles. It permits sparse wall returns near a through rim. The pedestal fit uses the rear disk and two upper levels. Each candidate is rebuilt with OCCT, projected back into the camera and screened separately in every view. At least 74% of the union of observed and rendered pixels must agree in depth within the larger of 1 mm and one pixel pitch. For pedestals an additional local screen checks planar patches away from tier edges. A return more than 1.2 mm from its level or a connected gap of at least seven pixels triggers refusal. Exactly one candidate must survive. These are engineering screens with no calibrated safety guarantee.

The [held-out opening challenge](GEN53.md) missed six small through holes. A sealed cavity can produce exactly the same camera input as a solid. If internal structure matters and independent evidence is unavailable, stop.

When a fit fails, inspect the part, obtain better views or provide an independently checked program through the existing review interface. Do not treat an accepted draft as evidence of a solid interior. Physical validation and operator review remain necessary.

## Check the source height against an independent instrument

For a measured review, add `--height-evidence "$PRIVATE/check"` on **both** the preview and export commands. Store the original instrument record in that directory as `height.log`. Write `height.json` there using the camera digest from the first preview and the SHA-256 of the exact log bytes. Replace every placeholder with actual evidence. Set the attestation to true only after checking independence, calibration and specimen identity.

```json
{
  "schema": "formacad.height-check.v1",
  "camera_sha256": "replace",
  "log_sha256": "replace",
  "independent_same_specimen": false,
  "reading_mm": null,
  "bound_mm": null,
  "tolerance_mm": null
}
```

Supply an absolute error bound and a positive tolerance up to 0.50 mm. The entire reading interval must fit inside the reconstructed **source** height tolerance. Disagreement stops publication. The check never rescales geometry. Review the new preview and use its new digest. Changing or omitting the evidence invalidates that reply. An ordinary preview remains available without this check. Require the `independent_height` field when reviewing a measured result. Neither the digest nor agreement proves the instrument was independent. Check other dimensions and interior features separately.

## Check independently observed interior counts

Use `--interior-evidence "$PRIVATE/check"` on both calls when an independent interior inspection exists. This can accompany the height check. Put the original inspection log in `interior.log` and supply `interior.json` in the same directory.

```json
{
  "schema": "formacad.interior-check.v1",
  "camera_sha256": "replace",
  "log_sha256": "replace",
  "independent_same_specimen": false,
  "method": "ct",
  "detection_limit_mm": null,
  "required_limit_mm": null,
  "observed": {"blind": null, "through": null, "shoulders": null, "sealed": null}
}
```

Specify the smallest relevant feature before review in `required_limit_mm`. The inspection's documented detection limit must be at least that sensitive. Use CT or existing serial section evidence (`serial_section`). Supply integer counts of blind bores, through bores, counterbore shoulders and sealed cavities, counting linked occurrences individually. A shoulder adds no extra bore. Stop if any count is unknown or the interior is more complex. Never copy predicted counts into the observation.

The check rejects conflicting counts, including every disclosed sealed cavity because no supported family represents one. Inspect `independent_interior` in the new preview. The command binds the evidence to confirmation and never infers an unseen cavity. Independently match the physical specimen to the inspection log. Two distinct specimens can have **identical camera digests**. Even truthful equal counts leave feature positions, connections and shapes unresolved.
