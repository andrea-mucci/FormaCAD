# Coordinate binding stress test

The [frozen prompts](results/frame/axis-probe.jsonl) contain 16 additional English requests, 102 independent edits and 118 total solid states. Split `axis_probe` uses IDs `axis_probe0000` through `axis_probe0015`. The SHA-256 digest is `f23e346eac28bee4d82240d8d2db1f7053be4569f8058c30a84a7543e58e2ce5`.

An AI assistant familiar with the supported schema authored these requests separately from the generator, without inspecting model predictions or new decoding rules. The file was frozen before evaluation. Keep the prompts, labels and edits out of training and checkpoint selection. The cases probe specific failure modes. Their small number, related phrasing and common authorship limit conclusions about human requests.

| ID suffixes | Coordinate challenge |
| --- | --- |
| 0000–0003 | Compound drill entries with equal coordinates, opposite signs, mixed units and edge distances |
| 0004–0007 | Parent placements and local offsets with reordered fields, signed values, zeros and reflections |
| 0008–0009 | Competing support bosses with symmetric or transposed placements |
| 0010–0011 | Equal local offsets in inches or millimetres, including reflected copies |
| 0012–0013 | Compound entry and parent placement in one design, with a cut on an earlier boss |
| 0014–0015 | Sibling cuts or two distinct parent references with equal magnitudes and differing signs |

The target gives each explicit measurement its own parameter, including numerically equal X and Y offsets. Each edit starts from the nominal design. Every feature's X parameter increases by 1.5 mm in its own probe, and its Y parameter decreases by 1.5 mm in a separate probe. Two more probes increase plate width by 8 mm or depth by 6 mm. These changes distinguish which axis a mention controls, which edge supplies an origin and which parent a child follows. A swapped assignment can reproduce the initial solid when two dimensions coincide.

The author verified every label reconstruction with `frame.labels` and every request and edit with `compile_graph`. Those checks establish consistency of the intended requests. Score model output separately by comparing nominal and edited solids, transferring edits by their defining mentions. Keep refusals in the denominator and report exact bindings separately from geometric agreement.
