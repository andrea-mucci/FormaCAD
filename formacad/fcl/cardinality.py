"""Experimental outer veto. The kernels have fixed piece counts, even when dimensions fit."""

MECHANICAL = dict(gear=2, shaft=2)

CAPACITY = {
    "plate": dict(plate=1, pocket=1),
    "spindle": dict(spindle=1, shaft=1, seat=2, bearing=2, hub=1, key=1, keyway=1),
    "gears": MECHANICAL | dict(bore=2),
    "transmission": MECHANICAL | dict(bore=2, key=2, keyway=2, bearing=4, clip=4, seat=4),
    "ornament": dict(body=1, foot=1, mouth=1, floor=1),
    "vase": dict(body=1, foot=1, mouth=1, floor=1),
}

TERMS = {
    "plate": r"plates?|slabs?|blanks?",
    "pocket": r"pockets?|recess(?:es)?|cavities|depressions?",
    "gear": r"gears?|pinions?|wheels?|gearwheels?",
    "shaft": r"shafts?|axles?|arbors?|arbours?",
    "seat": r"seats?|journals?",
    "clip": r"clips?|retaining rings?|circlips?",
    "body": r"vessels?|vases?|urns?|pots?|bodies|body|shells?|ornaments?",
    "mouth": r"mouths?|rims?|lips?|openings?|necks?",
    "foot": r"feet|foot|bases?",
    "floor": r"floors?|bottoms?",
}

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()

ADDITION = r"additional|extra|another|secondary|second|third|fourth|fifth|supplement\w*|spare|bonus|beside|as well as|duplicate\w*|both sides of|mirrored|tandem|twin|opposed|multiple|several|repeated|concentric pockets|stacked|double ended|parallel set|double row|coaxial pair"

UNSUPPORTED = r"lids?|caps?|plugs?|covers?|washers?|bearing races?|rings?|inserts?|spokes?|stems?|dividers?|partitions?|loops?|supports?|feet|fins?|pedestals?|discs?|saucers?|liners?|bosses|bridges?|partitions?|flats?|feet|bush(?:es|ings?)?|pulleys?|pads?|fasteners?|countershafts?|couplers?|couplings?|adapters?|posts?|brackets?|tabs?|stops?|steps?|sleeves?|sockets?|studs?|pins?|tongues?|cams?|rods?|cutouts?|spouts?|stages?|holes?|dimples?|sprockets?|ports?|knobs?|shelves|ledges?|drains?|beads?|medallions?|collars?|struts?|handles?|rails?|runners?|ridges?|bosses|hangers?|legs?|spindles|boss|fittings?"
