# FormaCAD Gen-14

Gen-14 addresses three questions. Can a reader recover the same editable part when dimensions move around in the sentence? Can it learn advanced placement from words? How can independent writers contribute without leaking evaluation prompts into training?

[Plate reader](MODEL14.md) · [Advanced operations](ADVANCED14.md) · [Spatial parts](SPATIAL14.md) · [Private collection](HUMAN14.md) · [Evidence](results/gen14)

## Results

| Evaluation | Gen-13 combined | Gen-14 combined |
|---|---:|---:|
| [Historical tasks](results/gen14/summary.json) | 1,231/1,249 | 1,231/1,249 |
| [Earlier wording, including controls](results/gen14/wording.json) | 355/372 | 355/372 |
| Gen-13 challenge, labels first | 59/60 | 60/60 |
| Gen-13 challenge, reordered | 0/60 | 60/60 |
| Gen-13 challenge, notes and conversational prompts | 4/8 | 4/8 |
| Gen-13 challenge, invalid controls | 60/60 | 60/60 |
| New stock permutations | 0/180 | 180/180 |
| New layouts correct in all six orders | 0/30 | 30/30 |
| New prose rewrites | 0/30 | 0/30 |
| New invalid controls | 30/30 | 30/30 |

The isolated Gen-14 reader recovered **180/180** new stock permutations, compared with 0/180 for the isolated Gen-13 reader. A matched fit with shuffled descriptions but the earlier scanner and decoder recovered 24/180. This suggests shuffling alone explains only part of the improvement. It does not isolate the contribution of each scanner or decoder change. All three isolated readers refused every new prose rewrite. On the earlier labels-first cases, the isolated reader fell from 59/60 to 48/60. Keeping earlier readers available helped preserve coverage.

The historical rerun had no gains or losses. Three incorrect direct proposals remain among the 696 historical design requests. The [14 additional development checks](results/gen14/check.json) passed. On the earlier wording suite, both versions verified 264 designs and correctly handled 91 controls.

The combined reader considers the new and earlier networks, explicit descriptions and verified CAD graphs. It keeps established attribution when readers agree. The isolated plate reader uses constrained decoding and geometry checks. A language design passes only when the named graph matches and both nominal and edited solids agree. Correct refusals or questions count on invalid controls. Historical tasks keep their own scoring rules.

The [Gen-13 challenge](results/gen14/language_combined.json) informed development. The [new order comparison](results/gen14/fresh.json) holds the feature wording fixed and varies the sequence of width, depth and thickness. Its 180 prompts represent 30 layouts. All six orders must pass to count a layout as stable. The harder prose variant changes several things at once. None of these generated tests measures independent human performance.

Open the [isolated reader example](results/gen14/reader/review.html) locally and select a dimension to inspect the source words and predicted assignment. The example gives thickness, depth and width in that order.

The long reader was trained from scratch on 4,096 synthetic designs. It uses shuffled wording and distinguishes labels before and after values. The sequence model can still be sensitive to order. The separate operation and spatial readers use attention over sets without clause positions. They learn assignments. Code copies numbers, enforces units, expands patterns, generates editable CAD and validates solids. The models remain small, and the project has not scaled to 100 million parameters.

### Operations and placement

The [advanced plate experiment](results/gen14/advanced.json) used 20 layouts with two phrasings each. All 40 supported descriptions passed, including edits. A [phrase dictionary](results/gen14/advanced_lookup.json) recovered the same 40 label assignments. The isolated network refused ten freer descriptions. The [original combined route](results/gen14/advanced_before.json) also missed all ten and made four incorrect direct proposals. It could drop a separate pattern instruction. A new full-clause rule binds row and column instructions to the preceding feature and passes the resulting phrases through the advanced reader. The [corrected route](results/gen14/advanced_combined.json) recovered all ten and refused all 20 invalid controls. The ten prose cases informed that correction and are development results.

The [spatial experiment](results/gen14/spatial.json) verified 63/63 reserved clause orders for two fixed shape families. An exact phrase dictionary also assigned 63/63 correctly. Both handled two of four freer descriptions. The [loft](results/gen14/loft/part.FCStd) and [sweep](results/gen14/sweep/part.FCStd) passed 20 native reimport comparisons in total. These small tests support using a restricted vocabulary. They provide little evidence that larger networks would help on those terms.

## Optional contribution

No participant responses were available for the public fit. To contribute, open one assigned training card offline. Describe the pictured part naturally before seeing model examples, then follow the second prompt. Use a stable anonymous writer code. If you consent to private local training, save the downloaded JSONL under `runs/private14/raw/`. Keep the file private. Nothing uploads automatically.

For multiple writers, assign each person to training or evaluation for the entire study. Give them only cards from that split. Two descriptions of one drawing are a pair. Count distinct writers and designs separately. The [collection guide](HUMAN14.md) covers consent, annotation, overlap checks, evaluation and private refitting. The released kit contains five training and five evaluation drawings. A blank card audit or a synthetic training smoke test cannot establish human generalization.

## Try the editable plate

Use the [README commands](README.md) to start. Review the proposed feature assignments and formulas before typing `accept`. The example starts with a counterbore located from the left and bottom edges. Three columns and two rows share the source dimensions. A horizontal slot remains centred. Try these edits.

```text
set plate width to 160 mm
set parameter f1_pitch_x to 52 mm
/fields
/save
/quit
```

The first column stays 25 mm from the left edge. Its X coordinate moves from −50 to −55 mm as the plate widens. The final column reaches X = 49 mm when the pitch changes. The number of instances stays fixed during these edits. The [FreeCAD document](results/gen14/demo/native/part.FCStd), [CadQuery program](results/gen14/demo/native/part.py) and [STEP solid](results/gen14/demo/native/part.step) contain the final design. The [OCCT audit](results/gen14/audit.json) checks four exported states. The [FreeCAD reimport](results/gen14/demo/native/reimport.json) independently rebuilds the same edits.

For an incomplete advanced description, replace a number with `?` while leaving its label in place. The conversation asks for each missing number and reruns prediction and geometry checks on the completed request. Use `undo` to revise an answer. Resume with `--draft FILE` and a fresh output directory. In the ordinary plate grammar, omitted fields and references also support the [Gen-13 clarification workflow](GEN13.md). Use `--resume FILE` for an approved editing session. A browser edit must be downloaded and opened with `--reviewed FILE`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
"$py" -m cadbench.example14 runs/example14 --native
"$py" scripts/occt-audit.py runs/example14/native --output runs/audit14.json
"$py" -m cadbench.cad_request export runs/my-chat14/chat/turn-002/request.json --output runs/export14
```

For a single proposal use `cadbench.cad_request propose "$prompt" --mode gen14 --output runs/proposal14`. Use `gen14-whole` to isolate the long reader. Automatic mode stays unchanged. Both modes accept a matching private `--long-weights PATH`. Inspect every interpretation. A valid solid can still encode the wrong dimensions or dependencies. These tests do not establish printability.

## Reproduce the comparisons

Use the environment above and the [seven transfer files](TRANSFER2.md). The historical rerun recomputes all Gen-14 cases against pinned Gen-13 results. The two earlier wording suites use published Gen-13 decisions. The new order comparison runs both systems. The separate pattern correction was added after the main benchmark started. A regression test checks that its routing condition matches none of those 2,049 requests. The advanced comparison reruns the affected route separately.

```sh
"$py" -m cadbench.bench14 --sources /path/to/seven-files --jobs 6 --cache runs/cache14 --output results/gen14 --verify
for suite in wording language_combined fresh; do
  "$py" -m cadbench.wording14 "$suite" --jobs 3 > "runs/$suite.json"
  cmp "runs/$suite.json" "results/gen14/$suite.json"
done
"$py" -m cadbench.advanced14_combined --jobs 2 > runs/advanced_combined.json
"$py" scripts/gen14-report.py runs/results14.html
"$py" -m unittest discover
```

A [separate diagnostic](results/gen14/language_prose.json) changed two phrases after the prose failures were observed. This recovered 28/30 isolated predictions. Those rewrites are excluded from the main scores and the released reader.

The next priority is to collect independent paired descriptions, inspect failure rates by writer and design, and expand beyond familiar operation words. Compare against simple phrase matching before allocating more compute.
