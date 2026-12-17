"""Experimental, veto-only sentence coverage. Never infer intent from a dropped clause."""

CONNECTORS = "a an the of at and only top as one two on in for by to its my with from".split()

VOCAB = {
    "plate": "plate stock blank slab flat rectangular single circular round blind pocket cut recess centered centred central centrally center centre top face surface along x y z axes",
    "gears": "free running freely fixed shaft shafts spur gear gears pair wheel wheels external drive an input output pinion follower common straight teeth",
    "transmission": "keyed keys two shaft shafts spur gear gears pair external transmission bearing bearings envelopes split retaining clips wheel wheels",
    "spindle": "keyed spindle shaft hub bearings bearing pair annular envelopes journals journal seats square key assembly",
    "ornament": "ornament ornamental vessel pot hollow decorated decorative raised ribbed ribs crossing crossed interlaced interwoven pattern relief",
    "vase": "fluted vase vessel hollow smooth profile mean outside outer diameters dimensions before relief fluting unfluted contour",
}

UNDECIDED = r"unspecified|undecided|unconfirmed|unknown|pending|open|choice|options?|either|or|between|missing|haven't|not decided|to be supplied|to be determined"
