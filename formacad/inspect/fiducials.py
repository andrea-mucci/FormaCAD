"""Compare independently surveyed fixture markers with both captures. Review only."""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from formacad.data.opposing import camera_digest
from formacad.inspect.alignment import repeat_screen

SCHEMA = "formacad.fixture.v1"
LIMIT_MM = 0.30
FIELDS = ("survey_mm", "initial_mm", "replacement_mm")
CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))


def _markers(rows):
    if (
        not isinstance(rows, list)
        or not 4 <= len(rows) <= 64
        or any(
            not isinstance(row, list)
            or len(row) != 3
            or any(type(x) not in (float, int) for x in row)
            for row in rows
        )
    ):
        raise ValueError("expected ordered XYZ marker positions")
    points = np.asarray(rows, float)
    if (
        not np.isfinite(points).all()
        or np.max(np.abs(points)) > 1e6
        or len(np.unique(points, axis=0)) != len(points)
    ):
        raise ValueError("invalid fixture markers")
    return points


def _enclosed(survey, initial, replacement):
    # Every depth ray lies inside this camera-centred cube, including side views.
    radius = max(
        32 * float(initial["pitch_mm"]),
        *(
            float(np.abs(obs[prefix + "depth_mm"].astype(float)).max())
            for obs in (initial, replacement)
            for prefix in ("", "negative_")
        ),
    )
    try:
        planes = ConvexHull(survey - initial["center_mm"]).equations
    except QhullError:
        raise ValueError("expected a surrounding 3D fixture") from None
    if not np.all((radius * CORNERS) @ planes[:, :3].T + planes[:, 3] <= 0):
        raise ValueError("survey must enclose the observed volume")


def compare(initial, replacement, record):
    """Correspondence is by row. Do not fit away common motion or discard outliers."""
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "initial_sha256", "replacement_sha256", *FIELDS}
        or record["schema"] != SCHEMA
    ):
        raise ValueError("invalid fixture record")
    if record["initial_sha256"] != camera_digest(initial) or record[
        "replacement_sha256"
    ] != camera_digest(replacement):
        raise ValueError("fixture readings belong to different captures")
    survey, first, second = (_markers(record[key]) for key in FIELDS)
    if not len(survey) == len(first) == len(second):
        raise ValueError("incomplete fixture correspondence")
    _enclosed(survey, initial, replacement)
    errors = {
        key: float(np.linalg.norm(delta, axis=1).max())
        for key, delta in (
            ("initial_to_survey_mm", first - survey),
            ("replacement_to_survey_mm", second - survey),
            ("between_captures_mm", second - first),
        )
    }
    return dict(
        status="consistent" if max(errors.values()) <= LIMIT_MM else "disagreement",
        limit_mm=LIMIT_MM,
        **errors,
    )


def screen(initial, replacement, action, record=None):
    result = repeat_screen(initial, replacement, action)
    result["image_decision"] = result["decision"]
    result["fixture"] = (
        dict(status="missing") if record is None else compare(initial, replacement, record)
    )
    if result["decision"] == "review":
        if record is None:
            result["decision"] = "obtain_fixture_readings"
        elif result["fixture"]["status"] != "consistent":
            result["decision"] = "repeat_or_realign"
    return result
