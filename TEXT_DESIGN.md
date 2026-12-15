# Design and revise a CAD draft from text

Gen-66 is a research prototype for **dimensioned English requests**. It accepts a small construction language. Each output requires inspection. No scan or reference model is required. The model predicts feature choices, a clarification decision and the role of each number. The compiler supplies the relationships and the solids.

## Run locally with a trusted private checkpoint

Use the repository's pinned CPU environment, run from the project root and set `WEIGHTS` to an absolute path to the verified Gen-66 checkpoint for seed 6600. This seed was designated for examples before scoring. The repository excludes weights, prompts from people and saved study data. [Training and benchmark instructions](GEN66.md) explain how the checkpoint was produced.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
WORK=$(mktemp -d)
cat > "$WORK/request.txt" <<'EOF'
Make a ring with a matching seat, flush at both ends. Ring OD 48 mm, ring ID 20 mm, height 16 mm, seat wall 5 mm, diametral clearance 0.6 mm, symmetric tolerance 0.05 mm per mating diameter.
EOF
python -m formacad design --request "$WORK/request.txt" --weights "$WEIGHTS" --output "$WORK/original"
```

Check the decision. An `ask` response writes no CAD. Supply a clearer request with all the critical values. A `review` response writes a fresh private directory. Verify the interpreted features, quantities, units, fit and assumptions before using anything. A failed geometry check or an invalid input exits with an error. Reuse of an output directory is refused.

| File under `original/draft/` | Use |
|---|---|
| `graph.json` | Editable source operations and values, computed links, part names and limitations |
| `assembly.step` | Reopened exchange geometry with bodies in their assembled positions |
| `ring.step`, `seat.step` or corresponding individual components | Separate exchange geometry for inspection |
| `receipt.json` | Decision, input and output digests, vocabulary diagnostics or requested edits, solid checks and STEP checks |

Keep the graph intact. Use source parameter names under `program.values` to make linked edits. Lengths use millimetres, angles use degrees and counts use integers. The edit command rebuilds both components and checks the results. It requires no network weights.

```bash
python -m formacad design --graph "$WORK/original/draft/graph.json" \
  --set diameter=52 --output "$WORK/revised"
```

For the specified dimensions, the seat bore should change from 48.6 to 52.6 mm. The graph derives a minimum diametral gap of 0.5 mm and a maximum of 0.7 mm from the two symmetric tolerances. This describes ideal concentric surfaces. Confirm the application’s required limits, materials and manufacturing process independently. A positive computed gap alone does not establish suitability.

## Request patterns

Use signed numbers immediately followed by `mm`, `cm` or `deg` as applicable. Give unqualified integers for counts. Include each quantity once. Use simple sentences or comma-separated clauses. The Gen-66 encoder normalizes number strings and uses 383 vocabulary entries including three special symbols. At inference, requests must fit in 192 tokens and 2,048 characters. A longer request is rejected in full. The review rule allows some unfamiliar filler words and unit spellings. Unrecognized terminology and ambiguous plate axes trigger clarification. The CLI checks for negations and conflicting fit labels before export. A confident interpretation can still be wrong when every word is familiar. Older trusted Gen-65 weights retain their own vocabulary, three families and stricter unknown-word rule.

**Opposed flanged bushings**

> Make a centered shaft in a round housing with two opposed flanged bushings, flanges out. Add a matching sleeve spacer between the bushings. Shaft diameter 24 mm, shaft length 126 mm, bushing wall 4 mm, barrel length 16 mm, flange thickness 3 mm, diametral clearance at both fits 0.6 mm, tolerance per mating diameter 0.05 mm, housing length 70 mm, housing wall 7 mm.

The [assembly guide](MECHANISM.md) explains the nine source dimensions and the insertion check. This example should produce five independent parts. Each bushing and the spacer should have a 24.6 mm bore. The housing bore should be 33.2 mm. The spacer should be 38 mm long. Removing the sentence requesting the spacer produces a four-part request. Choose the topology in the initial request. Named edits change dimensions within that topology.

For a new draft saved in `$WORK/shaft`, the following edit should give a 28.6 mm bushing bore, a 37.2 mm housing bore and a 48 mm spacer.

```bash
python -m formacad design --graph "$WORK/shaft/draft/graph.json" \
  --set diameter=28 --set span=82 --set height=17 --output "$WORK/shaft-revised"
```

**Mounting plate**

> Create a mounting plate. Length 120 mm, width 80 mm, thickness 12 mm, add corner through holes, hole diameter 6 mm, inset 12 mm, cut a central circular pocket, pocket diameter 22 mm, pocket depth 3 mm.

Length is X and width is Y. The optional corner pattern is fixed at four through holes with a common inset from both edges. The optional circular pocket is centred on the top face. Changing length preserves the inset. In the graph, `bore` controls the holes and `diameter` controls the pocket.

**Spiral planter with a saucer**

> Design a cylindrical planter. Outer diameter 110 mm, height 150 mm, wall 3 mm, floor 6 mm. Add spiral relief, 12 ribs, total twist +90 deg. Add drain holes, 7 drains, drain diameter 6 mm. Include a matching saucer, radial clearance 2 mm.

The diameter refers to the cylinder under the raised ribs. Positive twist turns counterclockwise as height increases, viewed from above. Spiral relief, drains and the saucer are optional. Relief rises 2 mm at its peaks. The drains lie on a circle with half the cylinder diameter. The saucer shares the wall and floor dimensions and has a 12 mm lip. Its **radial** gap is measured from the peak envelope. The ring example uses **diametral** clearance.

When the pot has drains, a central pedestal supports the base. The saucer is recessed by 2 mm below the openings. The floor parameter must then be at least 2.5 mm. An intact legacy flat-saucer graph is checked against its original links. On rebuilding, the compiler switches to the recessed version. Older drained trays with less than 2.5 mm of floor cannot be rebuilt as supplied. Request a thicker floor explicitly, for example with `--set floor=5`. The inspector checks that each outlet opens into the gap. Flow, stability, print support and strength require physical evaluation.

## Limits

* The graph is editable through named parameter changes. No native FreeCAD history, general constraint solver, motion simulation or conversational editing is provided by this command.
* Assembly relationships follow fixed formulas. Gear teeth, swept industrial brackets and free-form ornaments are outside the grammar.
* The checks inspect a generated graph and its geometry. A result can meet its own graph while disagreeing with a person's request. Inspect every interpreted value. No result grants production approval.
* Keep inputs and outputs outside Git. Only open trusted local checkpoints. The CLI executes a fixed CAD interface and never runs Python supplied in a prompt or graph.
