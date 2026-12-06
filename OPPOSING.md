# Opposing depth views

This paired synthetic acquisition tests whether observing the opposite surfaces improves stock measurements. It assumes an upright part, calibrated metric pitch and orthographic cameras in one registered frame. All cameras share one registration error. This is an optimistic model of a real multi-camera rig.

## Acquisition

`formacad.data.opposing.capture(program, seed)` builds the editable part with OCCT and tessellates it. `capture_triangles(triangles, seed)` accepts an independently tessellated surface. Both return a three-view observation and its six-view counterpart. Their first three depth images, masks and camera calibration are identical.

* Apply the frozen sensor's random 0.5 degree rotation about the world origin and 0.2 mm translation to the entire scene. The nominal pose is unavailable to the estimator. Consequently, midpoint errors include displacement from rotation away from the origin.
* Frame the transformed mesh with the same coarse 5 mm rounding and padded extent as the earlier sensor. Framing uses scene bounds and assumes the whole part fits in view. It does not supply the exact dimensions.
* Rasterize nearest hits on six 64 by 64 grids. Drop 5% of hits in each image, rounded to a whole ray. Add independent Gaussian depth noise with standard deviation 0.10 mm. A miss has mask false and stored depth zero.
* Recover normals from local finite differences of noisy depths. No mesh normals or interior surface samples enter the observation. There is no separate angular perturbation of these derived normals.

## Observation contract

The positive triplet uses `depth_mm` and boolean `mask`. Add both `negative_depth_mm` and `negative_mask` for the opposite triplet. Every triplet has shape (3, 64, 64) ordered X, Y, Z. Depth is the signed coordinate along the **positive** axis relative to the shared `center_mm`, even for a camera on the negative side. Positive and negative images have identical row and column orientation. For axis i, columns increase along (i + 1) mod 3 and rows along (i + 2) mod 3. Subtract 31.5 from the pixel index and multiply by scalar `pitch_mm` to obtain transverse offsets in millimetres.

`from_views(obs, seed)` regenerates the 512 points and normals solely from these fields. Six views use 256 samples from each triplet, preserving the point budget and the original positive depth tensor for the existing encoder. The encoder therefore has no extra rear image tokens. Missing views, incompatible signs or bad registration require checking the capture before interpretation. Array validation alone cannot diagnose calibration errors.

## Stock estimator

`measure(obs)` returns XYZ spans followed by the XYZ midpoint. This ordering differs from the historical envelope helper. Neither the training recipes nor the sampled cloud are needed.

Each observed side contributes a robust support coordinate. A narrow depth distribution gives the median face location. A lateral interquartile range above 1.5 mm suggests a curved side, so the estimate uses the outward 95th percentile. The cap estimate discards returns more than 1.2 mm behind the outward upper quartile before taking the median. This suppresses blind recess floors when enough cap area is visible.

With three views, the lower bound comes from the median first occupied pixel over transverse scanlines, shifted outward half a pixel. With six, it comes directly from the corresponding opposite depth image. This comparison measures acquisition together with the deterministic use of the new observations. Any improvement in these dimensions belongs to the measurement method.

These fixed heuristics assume broad exterior faces or rounded axial walls, limited tilt and the synthetic sensor's noise and size range. Large cavities, thin walls, substantial misalignment and occlusion can violate them. Bounds do not identify internal geometry. Repeated scans or independent measurements remain necessary before using a draft for manufacturing.

The optional registration sensitivity test adds a second independently oriented 0.5 degree rotation about the shared camera center and a 0.2 mm translation to the rear triplet alone. It renders the transformed surfaces again while reporting the original common calibration. Front images are unchanged. This intentionally violates the calibration distribution and tests sensitivity to undetected relative alignment error.
