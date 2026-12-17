"""Exploratory veto after the initial adversarial review. Never grants authority."""

FORBID = r"""(?x)
 (?:\b(?:under|over|at\s+(?:most|least)|up\s+to|around\s+\d|minimum|maximum|range|
 strictly|roughly|below\s+\d|above\s+\d|near|nowhere|without|avoid|exclude|lack|skip|omit|
 no|nor|neither|cannot|mustn.t|won.t|don.t|isn.t|wouldn.t|shouldn.t|can.t|reject|except|unless|
 slot\w*|notch\w*|scallop\w*|tapp\w*|counters\w*|knurl\w*|polyg\w*|rounding|flat[s]?\s+on|stamp\w*|
 thread\w*|drill\w*|screw\w*|drain\w*|flange\w*|hex\w*|chamfer\w*|fillet\w*|vent\w*|corner\w*|mirror\w*|
 protrusion\w*|engrave\w*|sinkhole\w*|through|underside|backside|opposite|inward|concave|emboss\w*|
 move|shift|reposition|rotate\s+it|eccentric|oblong|tilt\w*|angled|capped|closed|separate|spacer\w*|
 decide\w*|maybe|optional|increase|reduce|disregard|only\s+if|tolerance\w*|approx\w*)\b)
 |(?<![a-z])(?:inches|in\.|m|cm|dm|um|rad(?:ians?)?|mils?|thou|yards?|feet|inch)(?![a-z])
 |\d\s*in(?!\s+(?:x|y|z|diameter|height|depth|length|width|thickness|radial|total)\b)\b
 |[″′"“”µμ%/≈±<>≠~]|\d\s*['’]|\d\s*[x×]\s*\d
 |\d\s*[-–—]\s*\d|\d,\d|\.\d+\.\d+|(?<!\d)\.\d
"""

EXTRA = {
    "gears": r"helical|worm|crown|bevel\w*|internal|angled|herringbone|key\w*|hub\w*|double helix|planetary|rack|idler",
    "plate": r"below|pockets|recesses|holes?|bores?|bottom|back|sides?|base|square|oval|ellipse|two|pair|another|second|additional|triangular|trapez\w*|inclined|boss\w*",
    "vase": r"holes?|bores?|cut\w*|inverted|handle\w*|stripes?|rimless|legs?",
    "ornament": r"holes?|bores?|cut\w*|inverted|handle\w*|recessed|legs?",
    "spindle": r"taper\w*|steps?|cross|spline\w*|pin\w*|rollers?|bolts?|retainer\w*|locknut\w*|rectangular|keys",
}
