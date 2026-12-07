# Checking camera registration against a surveyed fixture

Two agreeing images can share the same error. The [replacement command](formacad/cli/request_view.py) now checks an independent reference before recommending manual review. It still checks that only the requested image changed, the opposing masks agree and repeated depths are consistent. Without the reference it reports the image decision separately and asks for readings if those checks passed. No branch approves an edit or changes coordinates. A standalone image archive supplied elsewhere carries no proof of this check.

## With supplied measurements

Use a rigid fixture with 4 to 64 distinct identifiable markers. Survey them independently in the intended world frame. Measure them again during the initial capture and the requested repeat, expressed in the same XYZ millimetre convention as the registered images. Use the same row order every time. An external tracker may be needed because the fixture must surround the capture. The survey convex hull must contain a cube about the camera centre with half-width equal to the larger of 32 pixel pitches and the largest absolute ray depth across both archives. This avoids extrapolating from a small or coplanar cluster.

The [screen](formacad/inspect/fiducials.py) compares each marker across every pair of readings. It refuses any Euclidean discrepancy over 0.30 mm. This exploratory limit was fixed before scoring. It has no calibrated coverage. For an exact rigid motion, displacement at an interior point is a convex combination of displacements at enclosing markers. Noise, a loose part, incorrect correspondence and shared systematic errors invalidate a physical guarantee. Check fixture stability independently. The method assumes a common frame across the initial six views.

Prepare three local JSON arrays of XYZ rows from instruments. Keep all inputs and the resulting record outside source control. Set the observation and replacement variables to the original and updated six-view archives. Use the policy and release digest from the [request study](RECAPTURE.md).

```sh
umask 077
python - "$OBSERVATION" "$REPLACEMENT" "$SURVEY" "$FIRST_READINGS" "$REPEAT_READINGS" "$FIXTURE" <<'PY'
import json, sys
from pathlib import Path
from formacad.cli.measured_draft import read_observation
from formacad.data.opposing import camera_digest
from formacad.data.private_io import read_unique

first, repeat, survey, initial, updated, output = sys.argv[1:]
record = dict(
    schema="formacad.fixture.v1",
    initial_sha256=camera_digest(read_observation(first)),
    replacement_sha256=camera_digest(read_observation(repeat)),
    survey_mm=read_unique(survey),
    initial_mm=read_unique(initial),
    replacement_mm=read_unique(updated),
)
with Path(output).open("x") as stream:
    json.dump(record, stream, allow_nan=False)
PY
python -m formacad.cli.request_view "$OBSERVATION" "$WEIGHTS" "$RELEASE_DIGEST" \
    --replacement "$REPLACEMENT" --fixture "$FIXTURE"
```

The two hashes bind validated camera arrays, including their data types. They can catch accidental reuse of a record. They cannot prove calibration, timing or authorship. Reacquire the readings whenever either capture changes.

## Frozen motion replay

The [replay](formacad/eval/fixture_motion.py) fixes 128 new synthetic box and cylinder designs by digest. It rejects normalized profile overlap with the three preceding compound releases, example and layout panels, the earlier motion panel and the new irregular outage panel. Each design gets one forced axial repeat, balanced across sides and stock types. A small irregular outage affects the original view. OCCT geometry is rendered again under each motion with 5% ray dropout and 0.10 mm Gaussian depth noise. A shared mounting perturbation affects the part before camera motion. Simulated fixture readings come from eight external markers at the corners of a 180 mm cube. Survey and capture readings have independent Gaussian noise of 0.03 mm per coordinate unless specified. Marker detection, visibility and correspondence are assumed. No simulator transform is supplied to the screen.

All counts below are referrals to review or passes of the stated component, out of 128 per condition. The same designs recur in every condition. These are registration checks with supplied measurements. There is no learned prediction, geometry fit or STEP export in this diagnostic.

| Condition | Images | Between captures only | All marker checks | Images and all marker checks |
|---|---:|---:|---:|---:|
| Aligned | 128 | 128 | 128 | 128 |
| Outage persists | 0 | 128 | 128 | 0 |
| Repeat shifts laterally by 0.5 mm | 72 | 0 | 0 | 0 |
| Repeat rotates by 2° around Z | 63 | 0 | 0 | 0 |
| Both captures shift by 0.5 mm | 128 | 128 | 0 | 0 |
| Both captures rotate by 2° | 127 | 128 | 0 | 0 |
| Part slips by 0.5 mm relative to fixture | 72 | 128 | 128 | 72 |
| Survey shares both captures’ 0.5 mm bias | 128 | 128 | 128 | 128 |
| Aligned, all marker noise raised to 0.09 mm | 128 | 41 | 4 | 4 |
| Repeat shifts by 0.15 mm | 96 | 128 | 127 | 95 |

The survey caught common camera motion only when it was independent. The combined check missed every shared survey bias and most part slips. It also let through 95 smaller shifts within the nominal screening limit. Increasing marker noise sharply reduced usable coverage. Even zero passes in 128 independent designs would allow a one-sided 95% binomial upper bound of about 2.31% for that simulation condition.

Do not infer motion prevalence or industrial tolerances from this simulation. A physical test needs independent calibration, checks for fixture slip and instrument uncertainty. Retain human review.

```sh
python -m formacad.eval.fixture_motion
python -m unittest discover -s tests -p test_fiducials.py
```
