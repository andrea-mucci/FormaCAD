# Compound rotations, parent references and reflection contrasts

The [generator](cadbench/frame_data.py) creates rectangular plates with inclined through-holes, holes or pockets attached to earlier bosses, or a mixture. These counts cover only this milestone's added complete designs. An operation group counts once even when mirrored. Every edit starts from the nominal parameters.

| Split | Designs | Feature groups | Independent edits | Use |
| --- | ---: | ---: | ---: | --- |
| train | 3,000 | 10,000 | 8,000 | Fit the model |
| validation | 160 | 531 | 426 | Select the checkpoint |
| frames | 36 | 120 | 198 | Reserved synthetic phrasing |
| independent | 16 | 46 | 61 | Separately written AI descriptions of advanced parts |
| reflections | 16 | 16 | 32 | Eight paired AI descriptions of earlier operations |

The three evaluation splits add 68 designs and 291 independent edits, or 359 solid states. Keep the evaluation prompts and edits out of optimization.

## Meaning of the labels

Each row contains a prompt, a structured request, a split and an ID. For every measurement in reading order, `roles` gives its local field and `bindings` identifies its editable parameter. The request stores lengths in millimetres and angles in degrees. The prompt omits all edit probes.

* A compound hole enters at the supplied top-face coordinates. Rotate the downward direction about global X by `angle`, then about fixed global Y by `tilt`. Both rotations have independent signed parameters. These examples always mention X rotation before Y rotation. They cannot establish recognition of arbitrary rotation order.
* A child cut names an earlier plain boss by **one-based feature index**, excluding the plate and counting each group once. “Previous” refers to the immediately preceding feature. The child stores this reference as `parent`. Its coordinates are signed local offsets from that boss's centre. The child's own reflection field is `none`. It follows the parent copies and their local orientations.
* A through cut removes material through the boss and base. A pocket starts at the boss top and may extend into the plate. Editing the boss height moves that top surface. Editing a parent coordinate moves its attached cuts. Cases with competing bosses also test edits to unrelated bosses.

## Generated split design

Separate deterministic random streams use the seed string `frames-01-` followed by the split. The six scenarios include a compound hole with a straight hole, a single supporting boss, competing boss choices, mixed compound and attached cuts, four potential parents, and two sibling cuts on one boss. Parent references include all four ordinal positions in every generated split.

The generator reserves the last phrase in each wording bank for the frames test and rejects repeated complete templates after masking measurements. Individual phrases, layout regions and operation sequences can recur. The generated geometry uses four separated regions and conservative clearances. The frames split tests language variation within that design family. It does not cover arbitrary support surfaces or unrestricted intersecting features.

## Additional frozen evaluation prompts

An AI assistant familiar with the schema wrote both sets separately from the generator, without inspecting model predictions. Neither set represents human accuracy.

The [independent cases](results/frame/independent.jsonl) include signs, fractional angles, inches, sibling cuts, nonadjacent support references, inherited copies and parent changes. Eight descriptions include a compound rotation. Fifteen child cuts occur across the set. Some cases combine both capabilities.

The [reflection pairs](results/frame/reflections.jsonl) use only operations available to the earlier model. The two requests in each pair differ solely in reflection. The same width and horizontal-position edits are applied to both. Report complete pairs alongside individual passes. A complete pair requires both nominal solids and every edit to match their respective targets.

| ID suffixes | Feature | Change |
| --- | --- | --- |
| 0000–0001 | Through hole | Single to left/right |
| 0002–0003 | Raised boss | Top/bottom to left/right |
| 0004–0005 | Vertical slot | Left/right to four positions |
| 0006–0007 | Pocket | Single to top/bottom |
| 0008–0009 | Inclined hole | Top/bottom to four positions |
| 0010–0011 | Bored boss | Single to four positions |
| 0012–0013 | Square opening | Left/right to top/bottom |
| 0014–0015 | Counterbore | Single to four positions |

Run `.venv/bin/python -m unittest tests.test_frame_data` to verify frozen file hashes, label reconstruction, split boundaries, parent order and geometric distinctions between paired references.
