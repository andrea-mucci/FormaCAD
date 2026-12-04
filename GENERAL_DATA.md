# Advanced placement and dependent feature supervision

The [generator](cadbench/general_data.py) adds four operation labels to the [earlier eight](UNIFIED_DATA.md). These counts describe the added examples only. A group may include mirror copies. Each edit starts from the original design.

| Added split | Designs | Feature groups | Designs with shared parameters | Edit probes |
| --- | ---: | ---: | ---: | ---: |
| Training | 5,000 | 15,040 | 2,330 | 11,722 |
| Validation | 250 | 753 | 126 | 580 |
| Advanced wording | 48 | 112 | 7 | 192 |
| Separately AI-authored | 16 | 33 | 5 | 41 |

## Geometry and labels

The rectangular plate lies in XY. Each inclined hole starts on its top face. Rotate a downward drill direction about global X or Y by the signed angle in degrees. A positive X rotation moves the exit towards positive Y. A positive Y rotation moves it towards negative X. A reflection moves both entry and exit. The entry can stay at a fixed inset from an edge while the plate changes size.

A bored boss combines a raised cylinder and a concentric hole through the entire assembly. A recessed boss has a blind cut measured down from the boss top. Changes to the boss height therefore move the blind floor. These operations use fixed parent and child relationships. General selection of arbitrary faces or parents remains outside this dataset.

Every row stores a prompt, a request, an ID, its split and two aligned label lists. In mention order, `roles` gives the local field and `bindings` gives the parameter name. Repeated names identify shared dimensions. For example, `diameter` on a bored boss means its outside diameter and `bore` means its inside diameter. A linked field references the preceding group's corresponding field. Lengths normalize to millimetres. Inclination retains degrees. The 90 degree included angle of a countersink selects its profile and has no separate editable angle label. The input excludes edit probes.

## Split design and limitations

The generator uses a separate deterministic random stream seeded with `general-v1-` followed by each split name. Every added training or validation design mixes at least one old operation with at least one new operation. This preserves the earlier exclusions of all-old feature combinations. It varies measurement order, units, conjunctions, reflection descriptions and placement origins. It rejects repeated complete prompts after masking numeric values and units. Individual words, clauses and geometry patterns may recur.

The advanced test reserves the last phrase from each language bank. Each of the four tilt-axis and boss-type pairs occurs 12 times. Sixteen cases also contain an older operation. Every case tests a plate width change, a tilt change, a boss dimension change and a horizontal placement change. Report all 48 designs and retain refusals. The generator uses four separated placement regions, two to four groups per part and tilt magnitudes between 10 and 27 degrees before edits. These choices limit the collision and language diversity of the benchmark.

The [16 separate prompts](results/general/fresh.jsonl) were written manually by an AI assistant familiar with the supported operations, before inspecting predictions. Their wording was authored separately from the generator. They include decimal angles, inch conversion, varied dimensions, explicitly shared fields and mixed feature histories. They provide a small diagnostic of phrasing sensitivity. Human-authored evaluation is still needed.

Run `.venv/bin/python -m unittest tests.test_general_data` to reproduce split checks and reconstruct the labels. The tests pin the independent file's SHA-256 digest, verify its geometry compiles and check every generated prompt against its intended parameter bindings.

## Blind contrast pairs

The [additional blind set](results/general/blind.jsonl) was authored separately after the training configuration and feature schema were fixed. Its AI author knew the supported operations and had written the earlier generator and fresh cases. The author did not inspect predictions or benchmark results when writing these pairs. The file was frozen before scoring. It adds 20 evaluation designs and 40 independent edits beyond the table above. Keep it out of training and checkpoint selection.

Each adjacent pair differs in one design instruction. Both members receive identical edits. Four pairs deliberately produce the same initial solid. Only an edit reveals whether the model retained the intended reference frame or shared parameter.

| ID suffixes | Changed instruction | First distinguishing state |
| --- | --- | --- |
| 0000–0001 | Positive or negative tilt about X | Nominal |
| 0002–0003 | Rotate around X or Y | Nominal |
| 0004–0005 | Reflect across Y or X | Nominal |
| 0006–0007 | Through bore or blind recess in a boss | Nominal |
| 0008–0009 | Shared or independent outside diameter | Increase the first boss diameter |
| 0010–0011 | Right inset or centred X coordinate | Widen the plate |
| 0012–0013 | Top inset or centred Y coordinate | Increase plate depth |
| 0014–0015 | One boss or reflections in both axes | Nominal |
| 0016–0017 | Shared or independent inner bore diameter | Enlarge the first bore |
| 0018–0019 | Offset from left or right edge | Nominal |

Report the number of complete pairs alongside individual successes. A complete pair requires both members to match their nominal and edited targets. These ten deliberately related contrasts provide a diagnostic of sensitivity to instructions. They cannot establish accuracy for arbitrary human requests.

Run `.venv/bin/python -m unittest tests.test_general_blind` to verify the frozen digest, label alignment, graph compilation and distinguishing reference solids.
