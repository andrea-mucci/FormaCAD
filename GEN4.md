# FormaCAD Gen-4

Gen-4 searches several interpretations of a dimensioned plate, builds their solids and asks which design to use when more than one survives. It retains the [Gen-3 neural models](GEN3.md). The main additions are candidate search, explicit measurement checks, interactive clarification, editable feature extensions and a small adviser trained on historical CAD prose. The CLI default remains unchanged. Select `--mode gen4` to run this version.

## Try a question

Follow the [installation](README.md#run-locally) and [FreeCAD setup](FREECAD.md). Run from the project root, choosing new output directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example4 import PROBE; print(PROBE)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen4 --output runs/choice
```

Open `runs/choice/review.html`. Both interpretations produce valid solids. The second hole could be referenced to the left or right edge. Widening the plate from 200 to 202 mm makes the left placement collide with the first hole. The selector moves the right placement to the top. The original left placement stays available because the trial edit was hypothetical. The page waits for an explicit choice before showing the editor. Switching choices discards unsaved edits.

For a scripted choice, inspect the numbered options in the CLI output or `proposal.json`. This example selects option 1 and opens a separate review path.

```sh
"$py" -m cadbench.cad_request answer runs/choice/proposal.json --choice 1 --output runs/chosen
```

Check the dimensions, anchors and dependencies. Confirm review in the page, download the request and export it with `"$py" -m cadbench.cad_request export path/to/reviewed.json --output runs/part`. Programmatic callers should treat `clarification.required` as a pending choice. Use `cadbench.search4.answer(proposal, id)` to select and revalidate a candidate. The top-level request is provisional whenever a question is pending.

## How the selection works

1. **Generate alternatives.** The parser expands supported explicit choices, including directions, edge references and paired numeric measurements. It can test both orientations of an unspecified slot. The learned segmenter searches up to four high-scoring partitions, alongside the original punctuation. Earlier and neural operation parsers propose typed graphs. This bounded search can miss valid readings.
2. **Respect explicit instructions.** The [wording checks](cadbench/evidence4.py) compare measurement order, recognized roles, reference edges and selected operation names with proposals. The recognizer covers specific constructions. Unsupported wording can be missed or rejected. Missing dimensions and unresolved requests can produce a clarification message instead of a proposal.
3. **Build real solids.** Deduplicate by editable request and ordered bindings. Compile each graph and execute it through CadQuery and OCCT. Reject invalid topology, stray geometry, ineffective cuts or unions, failed guards and nonpositive volumes. Several candidates can have identical nominal geometry and different editable behavior.
4. **Test competing designs.** If multiple distinct requests reach solid validation, try a 1% width increase, or decrease near the supported limit. Prefer candidates that survive. Break ties in parser order, preserving earlier operation preferences. A failed trial lowers priority. This is a deterministic rule with one hypothetical edit. It cannot prove general editability or infer intent from shape alone.
5. **Ask when interpretations differ.** The [selector](cadbench/search4.py) compares feature types, references, positions, formulas and bindings to identify distinguishing fields. Each numbered answer maps to an actual validated candidate. The review page includes the original checks and rejected readings. Rebuild after editing because the stored checks describe the original candidate.

The [placement example](results/gen4/probe/proposal.json) demonstrates geometry changing the order. The [slot example](results/gen4/choice/proposal.json) shows why volume alone cannot decide orientation. Both are development demonstrations. No reference answer participates in selection.

## New operations

Try the complete example with `"$py" -m cadbench.example4 runs/examples`. It generates two clarification pages, a sketch review page and native exports.

> Plate 160 x 120 x 10 mm. Rectangular through opening, X -40 mm, Y -20 mm, length 20 mm, width 12 mm. Repeat feature 1 in 3 columns and 2 rows with X pitch 40 mm and Y pitch 40 mm. Fillet the four outside vertical edges to radius 4 mm.

* **Rectangular through sketch.** Specify center X, center Y, length along X and width along Y as four comma-separated labelled measurements. The compiler builds a closed four-line profile and an extrusion cut. The example has six fully constrained FreeCAD sketches. Arbitrary free-form sketches remain outside this language path.
* **Patterns.** For a linear example use “Repeat feature 1 along X, 3 instances, pitch -30 mm.” Counts include the original. Pitch can be signed. The seed must be center-referenced, unmirrored and unattached, without child features. A grid uses both pitches. Counts are fixed during generation. Copies are linked features with editable pitch and shared sizes. Regenerate to change counts. The total remains limited to 16 feature groups and 64 independent plus derived dimensions.
* **Exterior finishes.** Apply one radius or equal setback to all four vertical corners, the top perimeter or the bottom perimeter. The compiler finishes the stock before feature cuts. See [finish syntax and tests](FINISH4.md). The browser preview shows the projected finish and marks an underside rim with a dashed line. Inspect the exported solid for finished edges.

These extensions use explicit syntax and deterministic compilation. Put ordinary operations and their dimension links first, followed by the optional rectangle, pattern and finish in that order, each in a separate sentence. The underlying transformer vocabulary remains unchanged. The [example request](results/gen4/demo/request.json) includes six edits covering pitch, profile size, rounding and combined motion. Both editable exports were reimported. The [independent STEP audit](results/gen4/audit.json) checked the original and all six edits. Geometry checks cannot establish printability, strength or fit.

## Human-authored training data

The [adviser](HUMAN4.md) uses 36 historical CadQuery comments and docstrings with operation labels derived from nearby code. The source manifest includes Git attribution, dates through commit history, line spans and hashes. This is historical evidence of contributor authorship without direct attestations. The adviser classified 22 of 28 excerpts from separate files correctly. It offered questions on 21, of which 19 matched the intended operation. This measures classification, not whether a person found a question helpful.

No new volunteer descriptions were available. The public CAD generator and boundary model did not train on new human prompts. The adviser only suggests a question after a failed interpretation. To collect original descriptions, open the [offline contribution form](scripts/human4.html). The [private workflow](HUMAN4.md#collect-original-descriptions-privately) validates contributor permissions and separates authors and layouts. It can train local intent or segmentation checkpoints. Private data and resulting weights stay outside the public release.

## Measured results

The main comparison reran 1,129 prompts. Ordinary design scores count the provisional choice, even when a question is pending. A successful result still needs review. The rows reuse layouts and measure different tasks.

| Task | Gen-3 hybrid | Gen-4 | Gen-4 choices pending |
|---|---:|---:|---:|
| Historical designs | 685/696 | 687/696 | 173 |
| Earlier language tests | 212/240 | 211/240 | 0 |
| Earlier operation descriptions | 31/32 | 31/32 | 5 |
| Sharing instructions | 20/32 | 20/32 | 0 |
| Gen-3 challenge, valid descriptions | 22/32 | 26/32 | 0 |
| Gen-3 challenge, invalid prompts rejected | 8/8 | 8/8 | 0 |
| Single-source formulas | 32/32 | 32/32 | 0 |
| Multi-source formulas | 24/24 | 24/24 | 0 |
| Earlier invalid instructions rejected | 10/10 | 10/10 | 0 |
| Published CAD examples | 6/7 | 7/7 | 1 |
| Development placement probes, including four questions | 8/16 | 16/16 | 4 |

The paired Gen-3 challenge gained two joined descriptions, one conversational formula and one mixed prompt. It still covers only eight distinct layouts. The earlier language suite lost one description of the shortest boss. Its comparative reference was rejected. Keep Gen-3 available for comparison.

Of the 687 historical passes, 516 needed no structured choice and 171 had a provisional match while awaiting an answer. None of the 1,129 main defaults changed at the final OCCT ranking step. The measured gains came before that step. The width trial remains useful for exposing sensitivity in the dedicated example.

The [historical comparison](results/gen4/summary.json) improved by two provisional passes. Gen-4 returned five wrong designs and rejected four prompts. It requested a choice on 173 historical prompts. The [controlled experiment](results/gen4/control.json) and the widening example demonstrate cases where geometry can change the preferred answer.

The [published CAD comparison](TRANSFER2.md) now covers the previously unsupported exterior rounding in CadQuery Ex003. All seven nominal parts and fourteen edits matched. One provisional design still required a reflection choice. These are familiar importer fixtures with authored descriptions.

### Two corrections during evaluation

The first run sometimes changed explicit coordinates or operation roles to make an impossible request executable. Those [initial results](results/gen4/pre-guard.json) are preserved. After inspecting failures, I added candidate checks and support for choosing between center and edge references. Treat the original placement prompts as development tests.

A separate evaluation author then supplied [24 fresh prompts](results/gen4/fresh.json). Gen-4 asked the intended question with both correct choices on 6/6 ambiguous prompts, matched 12/12 explicit requests and rejected 5/6 impossible ones. **The frozen result is 23/24.** Gen-3 scored 13/24. The inputs were AI-authored and share layouts. No human clarification sessions were measured.

The missed case swapped a 14 mm through diameter and a 9 mm counterbore mouth. The released code rejects that contradiction and asks which diameter should change. The new rule only handles clearly labelled pairs in one stepped-opening sentence. The [post-test replay](results/gen4/bore.json) passed 24/24 after the fix and verified that none of the 1,129 main inputs triggers it. This is a regression result. The explorer preserves the original 23/24. Other contradictions and ambiguities may still survive. Review every part.

### Next experiment

Collect consented descriptions from independent writers and measure how often a clarification actually resolves intent. Compare targeted questions against the current number of review interruptions. Extend the geometry trial to the dimensions that distinguish alternatives, especially shared drivers and edge references. Keep the new tests separate from the examples used to design these changes.

## Reproduce

```sh
"$py" scripts/gen4-report.py runs/explorer.html
"$py" -m cadbench.bench4 --verify --output results/gen4 --jobs 4
"$py" -m cadbench.bench4 --output runs/comparison --sources path/to/pinned-originals --jobs 4
"$py" -m cadbench.bench4_fresh runs/fresh.json
"$py" -m cadbench.bore4_eval runs/post-test.json
"$py" scripts/occt-audit.py results/gen4/demo --output runs/audit.json
"$py" -m unittest tests.test_gen4 tests.test_evidence4 tests.test_finish4 tests.test_human4 tests.test_bench4
```

The [benchmark protocol](BENCH4.md) explains matched-score reuse, answer scoring, the initial run and the correction. Full transfer scoring needs the [seven pinned originals](cadbench/transfer2_sources.json). The explorer checks the comparison hash, recomputes totals and reconstructs eligible primary programs. Legacy interpretations remain inspectable through their stored requests.

To reproduce the adviser, follow [the public source instructions](HUMAN4.md#reproduce-the-public-adviser). With that full CadQuery checkout, run `"$py" scripts/gen4-data.py runs/cq-history runs/data.zip` to reconstruct the attributed excerpts, license and separate evaluation inputs. No private contributions are included. The source repository distributes the reconstruction script and provenance. The generated local archive includes the normalized public text. All training and evaluation ran locally with no cloud charges.
