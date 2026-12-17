"""Conventions to confirm with the designer. Post-challenge, never silently convert."""

BASIS = {
    "plate": {
        "diameter": "diameter of the top recess",
        "depth": "depth below the top, not residual stock",
    },
    "gears": {
        "shaft": "outside diameter",
        "bore": "inside diameter",
        "backlash": "total circular gap",
    },
    "spindle": {
        "shaft": "outside diameter",
        "seat": "journal outside diameter",
        "gap": "diametral clearance and total keyway allowance",
        "hub": "outside diameter",
    },
    "vase": {
        **{
            k: "mean exterior diameter before relief"
            for k in ("foot", "waist", "shoulder", "mouth")
        },
        "amplitude": "radial excursion from the mean",
        "lower": "radial wall at cavity floor",
        "upper": "radial wall at rim",
    },
    "ornament": {
        "mouth": "rim outside diameter",
        "foot": "foot outside diameter",
        "swell": "mid-height radial addition",
        "relief": "outward radial relief",
        "wall": "radial thickness",
    },
}
