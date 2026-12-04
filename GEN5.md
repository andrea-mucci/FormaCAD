# FormaCAD Gen-5

Gen-5 aims to open the correct editable design with fewer interruptions. It keeps the whole-design parser, adds a small transformer for advanced operations, expands the human-language adviser and uses explicit wording to decide whether a choice can be skipped. This is still a bounded plate-design prototype. It has no general printability or mechanical performance guarantee.

## Try it

Follow the [local installation](README.md#run-locally) and [FreeCAD instructions](FREECAD.md). Select Gen-5 explicitly. Automatic routing and the earlier modes remain available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example5 import PATTERN; print(PATTERN)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen5 --output runs/my-pattern
```

Open the generated review page. Verify the origin, signed dimensions, copy count and edge treatment. Edit the parameters and save the reviewed JSON. Use a fresh output directory when exporting.

```sh
"$py" -m cadbench.cad_request export /path/to/reviewed.json --output runs/my-export
```

The [example](cadbench/example5.py) makes a rectangular window, repeats it in three columns and two rows, then bevels the upper rim. All three operations came through the neural decoder. Download the [FreeCAD document](results/gen5/demo/part.FCStd), [CadQuery source](results/gen5/demo/part.py) or [STEP solid](results/gen5/demo/part.step). The [audit](results/gen5/audit.json) checks the original and five edits. Tests also reimport both editable programs and compare their solids after those edits.

When the prompt determines a unique interpretation under the [clarification rules](POLICY5.md), the editor opens it immediately. Alternatives stay accessible. Switching discards unsaved edits. A genuinely ambiguous choice still blocks the editor. Try replacing PATTERN in the command with CLEAR or CHOICE and choosing another output directory. To select a numbered alternative from the CLI, run the following command.

```sh
"$py" -m cadbench.cad_request answer runs/my-choice/proposal.json --choice 2 --output runs/chosen
```

## How decisions are made

1. The existing parser searches operation boundaries and editable interpretations. Gen-5 can split a final exterior finish with competing edge groups into separate candidates.
2. A [35,492-parameter transformer](OPS5.md) predicts the extension operation, edge group and roles of numbers in each sentence. It copies measurements into the program. A small vocabulary pass handles terms such as underside and spacing of. Changed sentences retain their original wording in the trace. Unsupported predictions can fall back to the Gen-4 grammar. Inspect each operation's source in the proposal.
3. The compiler links repeated dimensions, checks constraints and builds candidate solids with OCCT. Valid geometry alone cannot establish intent.
4. A deterministic policy compares sentence-level evidence against alternatives. It can skip a blocking choice when the preferred reading agrees with explicit cues and every competitor conflicts. It never changes ranking. It also drops redundant reflection reminders. There is no learned confidence threshold for skipping questions. The original candidate set, conflicts and decision remain inspectable.
5. When parsing fails, the [question adviser](HUMAN5.md) can suggest a relevant follow-up. It trained on 113 historical CadQuery excerpts, including 77 newly extracted passages. These are attributed source comments and documentation. No new volunteer descriptions were collected. The advanced decoder trained separately on 5,400 synthetic instructions. The repository includes checkpoints, provenance and reconstruction tools. Keep private contributions local.

The adviser improved top-class accuracy from 22 to 23 of 28 CadQuery excerpts and from 15 to 18 of 21 external FreeCAD tooltips. Among the 21 CadQuery hints offered, correct hints fell from 19 to 18. A simple keyword baseline got 26 of 28 CadQuery classes right. These short texts do not test full design generation. See the masking experiment and private adaptation instructions in the data guide.

## Measured results

| Matched comparison | Gen-4 | Gen-5 |
|---|---:|---:|
| Historical direct matches | 516/696 | 657/696 |
| Historical choices required | 173 | 32 |
| Historical wrong returns without a choice | 3 | 3 |
| Historical matches including provisional choices | 687/696 | 687/696 |
| Other historical review reminders | 927 | 616 |
| Published CAD examples matched without a choice | 6/7 | 7/7 |
| Operation descriptions matched without a choice | 27/32 | 28/32 |
| Earlier language matches | 211/240 | 211/240 |
| Paired language challenge, valid prompts | 26/32 | 26/32 |
| Required questions across both earlier placement suites | 10/10 | 10/10 |
| Invalid controls rejected across earlier suites | 28/28 | 28/28 |

The default editable graph and ordered bindings stayed unchanged on all 1,153 prompts. All 143 newly direct choices passed their design checks. Historical blocking questions fell by 81.5%. Of the remaining 32, two still have a wrong default. Four historical requests were rejected. All seven published examples matched at nominal dimensions and across 14 edits. The pipeline reused 1,037 matched geometry scores. The measured improvement here comes from reduced interruptions. The separate advanced tests below exercise the new decoder.

A direct match passes the design checks without a blocking choice. Review reminders can remain. An incorrect direct return is counted separately. A provisional match may still require an answer. Rejections count as successes only on invalid controls. For an ambiguity task both intended answers must be offered. No human acceptance or completion time was measured.

### Advanced operations and wording

* On the synthetic development frames the final neural decoder recovered 97/108 operations and 25/36 complete programs. All 25 matched before and after a joint edit. The 11 failures involved Y patterns. Training changes followed inspection of the initial failures.
* The [composition cases](cadbench/compose5_cases.py) cover two layouts. Gen-4 passed 11/18. The [initial Gen-5 run](results/gen5/composition-initial.json) passed 12/18. After retraining, adding vocabulary normalization and handling shared edge nouns, the [regression run](results/gen5/composition.json) passed 18/18. This includes nine exact designs checked before and after editing, three required questions and six refusals. The corrections used these prompts.
* The [separately frozen stress test](BLIND5.md) improved from 12/18 to 13/18. Both versions returned only 3/8 explicit designs. Gen-5 offered both correct alternatives in 5/5 questions and refused 5/5 impossible requests. Five valid paraphrases were refused. The new suites are AI-authored and share layouts. The scores cannot estimate open-ended performance.

### Reproduction and evidence

The [comparison](cadbench/bench5.py) runs Gen-5 inference on every one of the 1,129 earlier prompts plus 24 follow-ups. It uses the pinned Gen-4 decisions for the first set and reruns the released Gen-4 parser on the follow-ups, including its counterbore correction. The original pre-correction score remains in [Gen-4](GEN4.md). No target or baseline result enters inference.

For unchanged editable graphs with identical ordered measurement bindings, the runner can reuse the prior geometry score for the same case. It always checks current clarification status. It rescores changed outputs, reimports the seven upstream originals and reevaluates question and rejection controls. The [summary](results/gen5/summary.json) reports reuse. Each [row](results/gen5/scores.jsonl) records outcomes, policy evidence and a prediction digest. Match unchanged designs to the same suite, group and ID in the [Gen-4 records](results/gen4/scores.jsonl). The historic prompts informed policy development. Treat them as regression coverage.

Place the [seven pinned source files](TRANSFER2.md) together. The commands below use a new output directory for a full comparison. Verification reruns inference and scoring against the published records. The component guides cover training and pinned source reconstruction.

```sh
"$py" -m cadbench.bench5 --sources /path/to/seven-files --output runs/comparison5 --jobs 4
"$py" -m cadbench.bench5 --sources /path/to/seven-files --output results/gen5 --jobs 4 --verify
"$py" -m cadbench.compose5 runs/composition5.json
"$py" -m cadbench.blind5 > runs/independent5.json
"$py" -m cadbench.example5 runs/examples5
"$py" scripts/occt-audit.py results/gen5/demo --output runs/audit5.json
"$py" scripts/gen5-report.py runs/results5.html
"$py" -m unittest discover
```

### Local training archive

With the full CadQuery history described in [the data guide](HUMAN5.md), the following commands reconstruct the verified training excerpts and package them with attribution, original source files and license notices. Only the 113 records in the training JSONL belong in the fit. Keep the upstream reference files out of training. They can contain evaluation text.

```sh
"$py" -m cadbench.human5 runs/cq-history --verify --local-train runs/train5.jsonl
"$py" scripts/gen5-data.py runs/cq-history runs/train5.jsonl runs/data5.zip
```

## Next experiment

Collect consented, complete design requests paired with reviewed operations and edits. Reserve independent writers and layouts for evaluation. Compare the rules with a learned decision to ask, measuring incorrect direct returns alongside the number of interruptions. Prioritize the rejected Y patterns and unseen wording before increasing model size.
