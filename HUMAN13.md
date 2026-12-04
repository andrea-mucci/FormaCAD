# Gen-13 learns what a measurement describes

Try `/dimensions The wall is 3 mm thick. I want a bore 2 cm in diameter.` during a Gen-13 editing session. FormaCAD asks whether 3 mm is the thickness and 2 cm is the diameter. You still need to identify the feature and request any edit. The helper has no access to the part and cannot change it. Gen-13 also offers these questions when its initial design reader rejects prose.

The standalone command shows each text span, millimetre conversion, proposed role, raw model score and review question.

```sh
py=.venv/bin/python
"$py" -m cadbench.human13 inspect 'The wall is 3 mm thick. I want a bore 2 cm in diameter.'
```

This is a separate 100,953-parameter neural classifier trained from scratch on measurements in historical user questions. **No new consented design submissions were available.** The [private Gen-13 workflow](#train-on-consented-whole-design-descriptions) accepts the existing contributor cards. Historical posts supply user wording for clarification. They provide no paired editable designs and did not train the whole-design transformer.

## What the benchmark measures

Each example contains one already located length. The target is its geometric role. The [report](results/gen13/human.json) includes every scored prediction, per-role counts, controls and errors. The trained model beat the nearest keyword by seven mentions on the three source communities and tied it on Blender. The data are too sparse to establish a reliable general advantage.

| Split | Accounts | Questions | Mentions | Majority | Nearest keyword | Neural without cue features | Released model | Correct targeted questions / asked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 253 | 294 | 443 | — | — | — | — | — |
| Validation | 46 | 56 | 85 | 18 | 72 | 71 | 75 | 59/61 |
| Held-out writers | 81 | 94 | 142 | 33 | 118 | 114 | 125 | 102/106 |
| Blender transfer | 61 | 62 | 92 | 21 | 82 | 73 | 82 | 63/64 |

On held-out writers, 106/142 mentions received a targeted question. The other 36 received a generic question. Four targeted questions suggested the wrong role. Correctness means that the suggested role agreed with the annotation. Nobody rated the usefulness of these questions. When the entire context lacked a recognized cue, the classifier got only 8/15 right on held-out writers.

A paired bootstrap resamples writer accounts with replacement, retaining all their mentions and both predictions. Across 4,000 replicates, the central 95% interval for the accuracy gain over the nearest keyword was 0.0 to +10.3 percentage points on held-out writers and −5.9 to +6.4 points on Blender. These intervals cover sampling variation within this collection. They omit annotation uncertainty, different training seeds and source selection effects.

## Corpus and annotation

The [attribution index](HUMAN13_SOURCES.md) links every question and contributor. The [machine-readable manifest](cadbench/human13_sources.json) fixes the exact 506 original revisions, dates, body hashes, account hashes and 762 labels. Dates and public bylines support historical human authorship. We have no independent attestation of how each writer composed the text. An AI assistant inspected the contexts and assigned all role labels. No second annotator reviewed them.

- Discovery used the first relevance page, up to 100 questions per query, on 3D Printing, Engineering, Woodworking and Blender Stack Exchange. Searches covered diameter, thickness, wide, length, height, deep, radius, spacing, width, thick, depth, long, tall and apart. Original revisions had to date from May 3, 2018 through October 31, 2022 UTC, identify an account and carry CC BY-SA 4.0. The manifest fixes the sample independently of changing search ranks.
- The [extractor](cadbench/human13_data.py) reads prose paragraphs, omitting linked text, code, block quotes and paragraphs containing URLs or dollar signs. Sampling favored explicit dimensional words within four tokens and took at most two mentions per post. It included 100 additional contexts outside that cue filter. Screening removed unsuitable topics, malformed or unsuitable examples and repeated normalized contexts. This deliberately enriched sample overrepresents straightforward dimensional wording.
- Each label stores a zero-based normalized paragraph index, character offset and role code. Codes are **d** diameter, **r** radius, **t** thickness, **w** width, **l** length, **h** height, **p** depth, **s** spacing or offset, and **u** unspecified or outside those categories. Annotation used local context, allowing conventional meanings such as nozzle diameter and layer height. A stated layer thickness counts as thickness. Ambiguous context and competing dimensions can make these judgments subjective.
- All mentions from one network account stay together. The first eight hexadecimal digits of the account digest modulo ten assign buckets 0–1 to test, 2 to validation and 3–9 to training. Blender stays separate, with overlapping accounts excluded. Similar phrasing can recur across writers. The assistant saw contexts while labeling and designing the vocabulary, so this evaluation is exploratory. A future independent test should freeze the vocabulary first and gather blinded annotations from multiple people.

## Training and limitations

The scanner accepts signed decimal lengths in mm, cm, spelled metric units and spelled inches. It converts units deterministically. It does not interpret compound dimensions, fractions, decimal commas, tolerances or ranges reliably. It can return individual endpoints, ignore measurements or include non-geometric values. Extraction recall, unit accuracy on arbitrary input, feature binding and complete design generation are outside this benchmark.

The network sees up to nine tokens on each side. The measured value and unit are removed, other numbers are masked, and author, title, site and split are excluded. Distance-weighted word and character trigram hashes preserve direction. Extra features identify nearby dimensional cues and the nearest cue. The keyword control uses that same vocabulary and breaks distance ties to the left. The neural ablation removes dedicated cue features while retaining the words.

A 48-unit ReLU layer, 20% dropout and nine output logits are trained with AdamW, learning rate 0.008, batch size 32 and seed 130. Both fits select epoch five of eighteen by validation cross-entropy. Validation also chooses a threshold on a 0.05 grid, including the option to abstain everywhere. One correct targeted question earns one point and an incorrect suggestion costs three. Ties favor fewer leading questions. At inference the selected threshold is 0.85. A lower score or an unspecified prediction prompts an open question. The softmax score is uncalibrated. Always check the role, unit, sign, feature and whether the writer wanted a change at all.

## Reproduce

The shipped checkpoint works offline. The first verification downloads original revisions from the [Stack Exchange revisions API](https://api.stackexchange.com/docs/revisions-by-ids), checks hashes, license, dates, identity and labeled offsets, refits both models on one CPU thread and compares checkpoint tensors and the complete report. Use the repository environment for exact numerical replay. Keep the optional source cache private and outside version control. A deleted or changed revision, API throttling or network outage can prevent a fresh download. An intact verified cache permits offline replay.

```sh
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m unittest -v tests.test_human13
"$py" -m cadbench.human13 verify --cache runs/human13/revisions
"$py" -m cadbench.human13 verify --cache runs/human13/revisions --offline
"$py" -m cadbench.human13 fit --cache runs/human13/revisions --offline \
  --weights runs/human13/retrained.pt --report runs/human13/retrained.json
```

## Train on consented whole-design descriptions

This separate, optional workflow trains the **Gen-13 whole-design transformer** on approved original descriptions of four- to eight-feature parts. It works locally. The published checkpoint has no contributor responses. A synthetic smoke test exercises private fitting and scoring. There is no measured improvement from independent contributors yet.

Use the [Gen-12 offline forms and annotation instructions](HUMAN12.md#collect-complete-design-requests-privately). Existing responses can be reused only within their granted permission. For a new collection, start in a private location. The examples use the ignored `runs/` directory.

```sh
umask 077
py=.venv/bin/python
mkdir -p runs/private13/{raw,annotated,test}
"$py" -m cadbench.human12_intake cards runs/private13/cards
```

Assign each writer one anonymous code and one group before collection. Share only the assigned forms. Keep approved training originals in `raw` and the untouched evaluation responses in `test`. Evaluation permission excludes training. Check provenance, permission, identifying details, ambiguous descriptions and near duplicates manually. Self-declarations and writer codes alone cannot establish authorship or independence.

Create one annotation sheet per training response. Substitute the actual file and code.

```sh
"$py" -m cadbench.human12_intake sheet \
  runs/private13/raw/formacad-train-4-A01.jsonl runs/private13/annotated/A01-4.jsonl
```

Mark exact operation, measurement and relationship spans in the sheet, preserving the submitted wording. Review the graph, units, links and permission before setting `reviewed` to true. Keep the JSON on a single line. If an annotation cannot replay, retain that wording only for permitted error analysis. Do not rewrite it as participant prose. Keep hard evaluation cases in the denominator.

```sh
"$py" -m cadbench.human13_intake \
  --train runs/private13/annotated/*.jsonl --test runs/private13/test/*.jsonl
"$py" -m cadbench.human13_intake \
  --train runs/private13/annotated/*.jsonl --test runs/private13/test/*.jsonl \
  --reviewed --output runs/private13/fit
```

The first command validates and counts both splits without fitting. The second requires an explicit local review and a fresh output directory. Both enforce consent flags, assigned design hashes, separate writers, layouts and operation orders, public wording and graph exclusions, and exact training annotation replay with Gen-13 normalization. They check evaluation inputs for collisions under both the public and augmented training vocabularies. Similar phrasing and related writers still need manual review.

The fit starts from random weights with the public Gen-13 training recipe. Only approved training text, graphs and spans enter the optimizer alongside the synthetic corpus. The shipped reader and private fit see the same held-out requests for scoring. Freeze the comparison before inspecting outcomes. Repeated tuning against those responses would invalidate them as a final test.

`aggregate.json` reports counts, verified gains and losses, matched links and equal-weight mean writer accuracy. Verification requires an exact editable graph plus agreement with the target solid before and after a predetermined edit. Refusals, wrong graphs and geometry failures stay in the denominator. Keep all files private, including the derived vocabulary, checkpoint, small-group results and design reviews.

To inspect a new description with the private checkpoint, set `prompt` locally. The public model stays unchanged.

```sh
"$py" -m cadbench.cad_request propose "$prompt" --mode gen13-whole \
  --long-weights runs/private13/fit/model13.pt --output runs/private13/review
"$py" -m unittest -v tests.test_human13_intake
```

## Attribution and reuse

Original questions belong to the [listed Stack Exchange contributors](HUMAN13_SOURCES.md) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [Stack Exchange licensing](https://stackoverflow.com/help/licensing). FormaCAD selected and segmented prose, normalized units and words, added AI annotations and trained a classifier. The repository includes attribution metadata and labels. Question bodies remain with their publishers. The manifest, attribution index, derived report and [dimension checkpoint](weights/human13.pt) are offered under CC BY-SA 4.0 to the extent rights apply. Keep attribution and the license with redistributions, describe changes and follow ShareAlike for adaptations. This notice covers those artifacts only. No endorsement is implied.
