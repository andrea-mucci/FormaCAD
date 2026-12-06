"""AI-written checks fixed before training the edit reader.

Each group starts from the same reviewed example. The prefix is replayed
from scratch. Each final message is an independent branch. Tuple targets
give the exact parameter and new value, including signed coordinates.
"""

GROUPS = [
    (
        ["Set the hole Y to -8 mm", "Set the boss height to 6 mm"],
        [
            ("Could you add another millimetre to it?", ("f3_height", 7)),
            ("Go back to the earlier dimension and use minus eleven instead.", ("f1_y", -11)),
            ("I'd like the previous one 2 mm higher.", ("f1_y", -6)),
            ("On that same feature, could its diameter be 14?", "refused"),  # linked
            ("Actually I'd prefer 0.8 cm for that.", ("f3_height", 8)),
            ("Could you shrink that by half a millimetre?", ("f3_height", 5.5)),
            ("Could you put it at 6 or 8 mm?", "refused"),
            ("Please don't increase the earlier one by 2.", "refused"),
        ],
    ),
    (
        ["Set the boss height to 6 mm", "Set the hole Y to -8 mm"],
        [
            ("Could you add another millimetre to it?", ("f1_y", -7)),
            ("Go back to the earlier dimension and use minus eleven instead.", "refused"),  # height
            ("I'd like the previous one 2 mm higher.", ("f3_height", 8)),
            ("On that same feature, could its diameter be 14?", ("f1_diameter", 14)),
            ("Actually I'd prefer 0.8 cm for that.", ("f1_y", 8)),
            ("Shift it down by three millimetres, please.", ("f1_y", -11)),
            ("Use 3 inches for the last one.", "refused"),  # impossible
            ("Make it twice the previous one plus a little.", "refused"),
        ],
    ),
    (
        ["Set the window length to 20 mm", "Set the hole diameter to 11 mm", "Undo"],
        [
            ("Could that be 2.3 cm long?", ("f2_length", 23)),
            ("Shave two millimetres off it.", ("f2_length", 18)),
            ("Give that same window a width of sixteen.", ("f2_width", 16)),
            ("I want the hole over at X minus forty.", ("f1_x", -40)),
            ("Move the window 0.25 inch right.", ("f2_x", 6.35)),
            ("Make the one before that 10 mm.", "refused"),  # no earlier focus
            ("A little narrower, please.", "refused"),
            ("Take 1 mm off the hole radius.", "refused"),
        ],
    ),
    (
        ["Set the hole diameter to 11 mm", "Set the window width to 13 mm"],
        [
            ("For the previous feature, I'd like Y at minus nine.", ("f1_y", -9)),
            ("The previous dimension needs another 2 mm.", ("f1_diameter", 13)),
            ("Can the width of this one come down to 1.1 cm?", ("f2_width", 11)),
            ("Could we go up by a quarter inch on that?", ("f2_width", 19.35)),
            ("Make that 9.5 across.", "refused"),  # width or diameter
            ("Please make the diameter 9 mm.", "ask"),  # hole or boss
            ("I might want the hole diameter to be 14 later.", "refused"),
            ("Move the hole left and the boss right by three.", "refused"),
        ],
    ),
]
