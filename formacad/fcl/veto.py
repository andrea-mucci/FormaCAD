"""Supplement after inspection. Every path can only withdraw a frozen decision."""

NOUN = {
    "length": r"(?:plate )?(?:(?:x )?length|x)",
    "width": r"(?:plate )?(?:(?:y )?width|y)",
    "thickness": r"(?:(?:z|plate|stock) )?thickness|stock|gauge|z",
    "diameter": r"(?:pocket |recess )?(?:diameter|dia)",
    "depth": r"(?:pocket |recess )?depth",
    "module": r"(?:gear )?module",
    "shaft": r"(?:main )?(?:shafts?|axles?)(?: (?:outside )?(?:diameter|od))?",
    "bore": r"(?:gear )?bores?(?: diameter)?",
    "face": r"(?:(?:hub|gear) )?(?:axial )?(?:face width|face|width)",
    "backlash": r"(?:total )?(?:circular )?backlash",
    "seat": r"(?:bearing )?(?:journals?|seats?)(?: diameter)?",
    "key": r"(?:square )?keys?(?: size)?",
    "gap": r"(?:total )?(?:clearance|gap)",
    "hub": r"(?:(?:outer|outside) )?hub(?: (?:outside )?(?:diameter|od))?",
    "height": r"(?:overall )?height",
    "floor": r"(?:floor|bottom)(?: thickness)?",
    "wall": r"(?:radial )?wall(?: thickness)?",
    "swell": r"(?:radial )?(?:bulge|swell)",
    "relief": r"(?:radial )?relief",
    "amplitude": r"(?:radial )?(?:flute )?amplitude",
    "upper": r"upper(?: radial)? wall(?: thickness)?",
    "lower": r"lower(?: radial)? wall(?: thickness)?",
    **{
        k: r"(?:mean )?(?:(?:outer|outside) )?(?:" + name + r")(?: (?:outside )?(?:diameter|od))?"
        for k, name in [
            ("foot", "foot"),
            ("mouth", "mouth|rim|lip"),
            ("waist", "waist"),
            ("shoulder", "shoulder"),
        ]
    },
}
