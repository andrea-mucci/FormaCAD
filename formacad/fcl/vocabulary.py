"""Finite project lexicon for an advisory reviewer. No language training or authority."""

COMMON = """
 a an the these this its it i i'm i'd need like want please can could you my me our we
 of to on for with at in from along around into between across end by per each
 and as if when so that which where give make build cut machine mill turn model draw form
 is are be have has there uses set use put take lay out fit give leave add create design
 need needs should must always shall would measures measure measuring measured exactly
 overall dimension dimensions sizes size all same both one single two common shared total
 mm millimeters millimetres millimeter millimetre plus minus more less than larger smaller
 greater wider narrower thicker thinner double half twice follows follow linked links link
 tied track tracks keep stay stays match matches equal equals identical respectively
 chosen either or choose pick still deciding undecided selected go let's specify
 diameter diameters dia ø ⌀ outside external inside width wide length long thickness thick
 height tall high
""".split()

SHAPE = {
    "plate": """plate rectangular rectangle blank stock plan part block x y z direction
         top upper surface face dead centre center centered centred central middle centrally
         circular round flat blind pocket recess depth deep down""",
    "gears": """gears gear wheels wheel pair spur straight meshing mesh teeth tooth driver driving driven
         input output pinion motor follower module axial axially face faces shafts shaft bore bores bored
         holes hole circular tangential backlash pressure angle degrees degree""",
    "spindle": """spindle keyed square key shaft journal journals bearing bearings seat seats
         envelopes envelope annular hub face axial keyway bore gap clearance allowance""",
    "vase": """vase vessel foot waist shoulder mouth rim base lip bottom cavity floor wall thicknesses
         lower upper walls top taper tapering fluted outer mean before amplitude relief fluting
         flutes flute twisting spiral twist total radial turns projection winding helically""",
    "ornament": """vessel ornament ornamental ribs interlaced crossing outer foot mouth base rim floor swell
             bulge radial axial relief outward twist cycles bands rib wall overall""",
}

ANGLES = """counterclockwise anticlockwise ccw degree degrees twist twisted seen
 viewed looking above below view up top bottom through rise turn rotates rotating""".split()

COUNTS = """three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty""".split()
