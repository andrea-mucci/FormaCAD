# Independent descriptions for Gen-14

**No consented participant submissions were available for this release.** The public Gen-14 design reader trains on synthetic descriptions. Its generated and assistant-written benchmarks cannot establish performance with independent writers. The [historical measurement study](HUMAN13.md) covers a separate task.

This kit collects two requests for the same editable part. The first captures the writer’s own phrasing. The second asks them to change the order of dimensions. Each writer and layout stays on one side of the training and evaluation split. Both requests remain together.

## Prepare the study

Use the [local environment](README.md#run-locally). The prebuilt archive contains the same ten offline pages and collector instructions as the following commands.

```sh
umask 077
py=.venv/bin/python
mkdir -p runs/private14/{raw,annotated,test}
"$py" -m cadbench.human14_cards kit runs/private14/cards
"$py" -m cadbench.human14_cards kit runs/private14/cards.zip
"$py" -m cadbench.human14_cards audit > runs/private14/audit.json
cmp runs/private14/audit.json results/gen14/human_cards.json
```

The [card audit](results/gen14/human_cards.json) checks public graph overlap and compares each compiled part with a separate construction before and after edits. Both sets span four through eight features. Training cards have aligned rows. Evaluation cards alternate the sign of successive Y coordinates. The ten operation orders are distinct. Only the two four-feature orders occur with different geometry among the 4,096 synthetic training rows. All ten cards passed the original and edited geometry checks.

1. Freeze the model, scoring rules and writer assignments before opening test responses. Give each person a stable anonymous code across collections. Keep a private assignment ledger to prevent a returning test writer appearing in training. Prefer one card per writer for a clean first-request measurement. Balance writers across layouts.
2. Send only the assigned HTML file. Avoid model examples, suggested wording and coaching. Tell participants who will hold the files, the retention period and how to withdraw before fitting. Participation is optional.
3. The writer opens the page offline in a current browser with Web Crypto. A diagram and table show positions, sizes and live links. The page locks the first response before revealing the rewrite instruction. Both texts stay in memory until the writer chooses to download a JSONL file. The page sends no network requests.
4. The writer may return the file privately. Save original training files in `runs/private14/raw` and original test files in `runs/private14/test`. Keep the complete cohort together for overlap checks. Preserve the revision of the collection code used to issue the cards.

The checkboxes record self-attested authorship, rights and permission. Test permission covers evaluation only. The card identity binds the assigned design, split, use terms and page template. A second SHA-256 checksum covers that identity, writer code and both responses. These checks detect accidental mismatches. A digest is no proof of identity, consent or independent authorship. Review those separately.

## Score test responses without training

```sh
"$py" -m cadbench.human14_intake evaluate --test runs/private14/test/*.jsonl
```

This scores the shipped Gen-14 neural reader alone. It retains difficult, incomplete and unrepresentable descriptions. A verified response needs the exact named graph plus matching nominal and edited solids. Results include refusals, incorrect proposals, failed geometry, link counts, writer averages and four paired counts. Those counts show whether both descriptions worked, only one worked, or neither worked.

Count each pair once when reporting stability. Two requests from one writer are correlated. Repeated writers and layouts also limit independence. The second prompt requests an order change. Writers can change other wording or omit details. Check whether they followed the instruction and report deviations separately. A score difference alone cannot isolate word order. The exact named graph criterion can also reject a semantically equivalent reordering of features.

## Annotate only training files

Create a separate sheet for each original training download. Replace the example filename with the assigned code. The command prints the expected editable graph.

```sh
"$py" -m cadbench.human14_intake sheet \
  runs/private14/raw/formacad14-train-4-A01.jsonl \
  runs/private14/annotated/A01-4.jsonl
```

The sheet embeds the unchanged response. Edit only `labels` and `reviewed`. Each of `natural` and `reordered` has a `marked` copy of the text. Insert markers without changing any original character.

| Target | Example marker |
|---|---|
| Plate and ordered feature nouns | `[[plate:plate]]`, `[[f1:boss]]` |
| Signed measurement, excluding its unit | `[[f1_x:-60]] mm` |
| Independent stock size | `[[thickness:11]] mm` |
| Complete relationship phrase | `[[f2_y:same as feature 1]]` |

Mark every operation and every parameter or relation once. The importer locates units, checks exact spans after Gen-14 normalization and reconstructs the assigned graph from the labels. A reviewer must still check that each phrase really expresses the target. If the reader cannot represent a training description, restore its unmarked copy and set its `exclude` value to `incomplete`, `unsupported` or `ambiguous`. This keeps the other description eligible. Report excluded counts. Never rewrite a contributor’s request to improve the score. Set the sheet’s `reviewed` field to `true` after review.

## Compare a private fit

```sh
"$py" -m cadbench.human14_intake compare \
  --train runs/private14/annotated/*.jsonl --test runs/private14/test/*.jsonl

"$py" -m cadbench.human14_intake compare \
  --train runs/private14/annotated/*.jsonl --test runs/private14/test/*.jsonl \
  --reviewed --output runs/private14/fit
```

The first command validates the cohort and builds reference geometry. For fully annotated training pairs it also counts actual changes to stock order, field order within any feature, and both. Pairs with only one usable annotation stay out of that count. The second confirms review, trains a fresh Gen-14 reader on the public synthetic corpus plus eligible training descriptions, then evaluates both checkpoints against the same test pairs. Only wording, labels and target graphs reach the private training call. Use a fresh output folder. It contains `model14.pt` and `aggregate.json`. Compare the count of pairs verified in both phrasings alongside wrong proposals and refusals. Differences can include training variance. For a controlled comparison, also repeat a synthetic-only fit on the same hardware.

Checks reject repeated wording within the cohort and against the public training corpus, the earlier Gen-13 wording and paired benchmarks, and the Gen-14 language challenge. They reject repeated writer/card assignments, public graph matches and any writer, layout, graph or operation order crossing the private splits. They also check for test inputs indistinguishable from training inputs under the original and expanded vocabularies. Writer codes cannot reveal aliases. Keep held-out data separate across multiple runs and retire a test set once it informs model changes.

**Keep all individual records, annotations and resulting weights private.** The local `runs/` directory is ignored by Git. Share only anonymous aggregate results when the cohort is large enough to avoid identifying anyone. The [tests](tests/test_human14.py) use synthetic fixtures to exercise consent checks, offline download, leakage rejection and a small training run. They contribute no participant evidence.
