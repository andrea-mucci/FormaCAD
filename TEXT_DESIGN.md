# Design and revise a CAD draft from text

Gen-74 is a research prototype for **dimensioned English requests**. It accepts a small construction language. Each output requires inspection. No scan or reference model is required. The model predicts feature choices, a clarification decision and the role of each number. Three additional predictions identify a missing field, the direction of a spiral and the convention used to state a clearance. Since Gen-69 the model also predicts which component owns a quantity and whether a request looks complete, contradictory, unsupported or incomplete. The compiler supplies the relationships and the solids.

## Run locally with a trusted private model directory

Use the repository's pinned CPU environment and run from the project root. For Gen-74 set `WEIGHTS` to the absolute path of the verified **directory** containing `7100.pt`, `7101.pt`, `7102.pt`, `release.json` and the matching `review.json`. Keep Gen-71, Gen-73, Gen-74 and each matched control in separate directories. The Gen-74 release identifies the piece inventory and the v7 checkpoint encoding. They deliberately reuse the same seed numbers. Only Gen-73's main checkpoints carry a quantity loss weight of 0.15. The loader checks this independently of filenames. Gen-72 uses 7200 through 7202. The matched controls cannot vote. Gen-70 uses seeds 7000 through 7002. Gen-69 uses seeds 6900 through 6902. Gen-68 uses seeds 6800 through 6802. Gen-67 uses seeds 6700 through 6702. A single v3, v4, v5, v6 or v7 checkpoint cannot issue a design. The CLI checks the three checkpoint hashes, seeds, training fingerprints and vocabularies. Use only a trusted local directory. Local hashes alone cannot authenticate a third party's files.

The frozen command's help lists directories only through v6. The loader also accepts a verified Gen-74 v7 directory and reads its tokenizer settings from the receipt.

For [Gen-66](GEN66.md) or earlier text models, pass the trusted individual checkpoint path. The earlier checkpoints retain their original encoding and review policies. The Gen-74 release excludes model weights, human contributions and saved study data. See the [training and calibration instructions](GEN74.md) for reproduction.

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

## Correcting a dimension

Gen-73 and Gen-74 can check one explicit replacement such as “use width 80 mm, not width 90 mm” in a plate description. Repeat the same field label and unit on both values. The [reviewer](formacad/inspect/design_measurements.py) checks which occurrence each model selected, verifies the active value against the graph, and passes the remaining requirements to the existing design checks. It cannot change a predicted assignment. Mixed units, ambiguous shorthand, incompatible fit conventions and simultaneous requirements can trigger a question. Even a well-formed correction may be withheld. For a new request, give only the current value for each field. For a known draft, edit the saved graph and inspect the resulting dimensions. The text command does not retain previous turns.

If a value was withdrawn without a replacement, leave it unresolved. The model may ask a generic question or misidentify the missing field. Confirm the original drawing before continuing. Never take the highlighted phrase as authorization to use an obsolete value.

## Request patterns

Use signed numbers immediately followed by `mm`, `cm` or `deg` as applicable. Give unqualified integers for counts. Include each quantity once. Use simple sentences or comma-separated clauses. Gen-74, Gen-73 and Gen-71 use the same 540 vocabulary entries, including three special symbols. Gen-72 uses 604. Gen-70 uses 517, Gen-69 uses 494, Gen-68 uses 457 and Gen-67 uses 446. All eight preserve drawing rows by treating each line break as a semicolon. Gen-66 uses 383 entries and discards line breaks. Requests must fit in 192 tokens and 2,048 characters. A longer request is rejected in full.

Gen-74 combines 540 learned pieces into word vectors. It can represent some unfamiliar words even when the reviewer flags them. Its review sheet shows both the unknown word count and the unknown piece count. Zero unknown pieces tells you that the spelling can be represented. Check the meaning, the source of each number and the exported geometry yourself.

Gen-74 requires three separately trained encoders to agree on the entire operation list and every copied number. The reviewers check quantities, conflicting labels, feature requests and some negations. A veto or disagreement can produce a clarification even on a complete request. Resubmit a complete specification with one labelled value per line. Each request is independent.

For seats and bushings, specify **diametral** clearance. For a saucer, give the **radial** gap on one side. A mismatch can change a clearance by a factor of two. In a synthetic check, the reviewer accepted unanimous proposals that treated a per-side gap as a diameter difference. Always check the interpreted convention and resulting mating diameters. Give twists as signed degrees, positive counterclockwise as seen from above when moving from bottom to top. Gen-68 through Gen-74 have a direction prediction for a positive magnitude accompanied by “clockwise” or “counterclockwise” viewed from above, from bottom to top. The word check can still reject those terms. A conflicting sign or direction should trigger a question.

**Reading a fit.** Gen-68 through Gen-74 can convert an explicitly labelled per-side gap on a ring or shaft into the design's diameter difference. For instance, a radial clearance of 0.3 mm means a diametral gap of 0.6 mm. For saucers the graph stores a radial value, so a 4 mm diametral gap means 2 mm on either side. Give the fit and the tolerance in separate clauses. Both `±0.05 mm` and `+/-0.05 mm` are read as a symmetric tolerance when labelled as such. Explicitly identify which part each dimension describes. If the program asks for a particular missing field, check the question against the drawing and resubmit a complete specification. The selected field can be wrong.

**Component dimensions**

Name both components even if their wall thicknesses are equal. Give the bushing wall separately from the housing wall. Give axial barrel length separately from flange thickness. On a planter, identify both the side wall and floor. Gen-69 through Gen-74 check each of these competing thicknesses against a distinct labelled value. A wrong assignment, a missing unit or two competing labels in the same clause may withhold the draft. Unsupported geometry and contradictory requests can produce different clarification messages. Check the message against the original request.

**Opposed flanged bushings**

> Make a centered shaft in a round housing with two opposed flanged bushings, flanges out. Add a matching sleeve spacer between the bushings. Shaft diameter 24 mm, shaft length 126 mm, bushing wall 4 mm, barrel length 16 mm, flange thickness 3 mm, diametral clearance at both fits 0.6 mm, tolerance per mating diameter 0.05 mm, housing length 70 mm, housing wall 7 mm.

The [assembly guide](MECHANISM.md) explains the nine source dimensions and the insertion check. This example should produce five independent parts. Each bushing and the spacer should have a 24.6 mm bore. The housing bore should be 33.2 mm. The spacer should be 38 mm long. Removing the sentence requesting the spacer produces a four-part request. Choose the topology in the initial request. Named edits change dimensions within that topology.

For a new draft saved in `$WORK/shaft`, the following edit should give a 28.6 mm bushing bore, a 37.2 mm housing bore and a 48 mm spacer.

```bash
python -m formacad design --graph "$WORK/shaft/draft/graph.json" \
  --set diameter=28 --set span=82 --set height=17 --output "$WORK/shaft-revised"
```

### When a bushing length is unclear

A flanged bushing has two lengths a reader might call its length. In the example above the barrel extends 16 mm inside the housing and the flange adds 3 mm outside. Calling the part “16 mm long” could change the insertion by 3 mm. Gen-70 and Gen-71 separately check the housing length and the insertion. Keep the rest of the request and write these as three separate lines.

~~~text
Housing length 70 mm
Barrel length 16 mm
Flange thickness 3 mm
~~~

If you mean the entire bushing measures 16 mm including a 3 mm flange, use a 13 mm barrel. The reviewer will not perform this subtraction on ambiguous input. If you see a question, resubmit the whole request. The command keeps no conversational state.

### Inspect the phrases behind a shaft request

Save your shaft request in `$WORK/shaft.txt`. With a trusted Gen-71, Gen-72, Gen-73 or Gen-74 directory you can generate a private, offline review sheet.

```bash
python -m scripts.inspect_phrases "$WORK/shaft.txt" "$WEIGHTS" "$WORK/inspection"
```

Open `inspection/review.html` locally. For a returned shaft draft, expand each of the nine fields. The highlights show which number lies between the predicted start and end tokens. Compare the three excerpts with your original wording, especially for the two walls, the bushing insertion and the fit convention. A per-side clearance and a diametral clearance have different values. Agreement checks the three raw role predictions and the three predicted phrase locations. All three models can make the same mistake.

Gen-73 and Gen-74 also display one row for each quantity in the original order, for all four families. Compare the source label, unit and each encoder’s assignment. Check that the obsolete occurrence is marked **Superseded** and the intended occurrence is marked **Active**. An unresolved row can mean the encoder withheld its draft. Recognition of an explicit withdrawal can identify the open field even when an encoder declined. The statuses apply to the individual draft before final review. They do not prove the drawing is correct.

The sheet uses the same review checks as the command. A question leaves the final drawing unresolved. This diagnostic never changes the graph and cannot authorize a draft. It includes a copy of the input. Keep the entire output directory private.

### Mounting plate

> Create a mounting plate. Length 120 mm, width 80 mm, thickness 12 mm, add corner through holes, hole diameter 6 mm, inset 12 mm, cut a central circular pocket, pocket diameter 22 mm, pocket depth 3 mm.

Length is X and width is Y. The optional corner pattern is fixed at four through holes with a common inset from both edges. The optional circular pocket is centred on the top face. Changing length preserves the inset. In the graph, `bore` controls the holes and `diameter` controls the pocket.

### Spiral planter with a saucer

> Design a cylindrical planter. Outer diameter 110 mm, height 150 mm, wall 3 mm, floor 6 mm. Add spiral relief, 12 ribs, total twist +90 deg. Add drain holes, 7 drains, drain diameter 6 mm. Include a matching saucer, radial clearance 2 mm.

The diameter refers to the cylinder under the raised ribs. Positive twist turns counterclockwise as height increases, viewed from above. Spiral relief, drains and the saucer are optional. Relief rises 2 mm at its peaks. The drains lie on a circle with half the cylinder diameter. The saucer shares the wall and floor dimensions and has a 12 mm lip. Its **radial** gap is measured from the peak envelope. The ring example uses **diametral** clearance.

When the pot has drains, a central pedestal supports the base. The saucer is recessed by 2 mm below the openings. The floor parameter must then be at least 2.5 mm. An intact legacy flat-saucer graph is checked against its original links. On rebuilding, the compiler switches to the recessed version. Older drained trays with less than 2.5 mm of floor cannot be rebuilt as supplied. Request a thicker floor explicitly, for example with `--set floor=5`. The inspector checks that each outlet opens into the gap. Flow, stability, print support and strength require physical evaluation.

## Limits

* The graph is editable through named parameter changes. No native FreeCAD history, general constraint solver, motion simulation or conversational editing is provided by this command.
* Assembly relationships follow fixed formulas. Gear teeth, swept industrial brackets and free-form ornaments are outside the grammar.
* The checks inspect a generated graph and its geometry. A result can meet its own graph while disagreeing with a person's request. Inspect every interpreted value. No result grants production approval.
* Keep inputs and outputs outside Git. Only open trusted local checkpoints. The CLI executes a fixed CAD interface and never runs Python supplied in a prompt or graph.
