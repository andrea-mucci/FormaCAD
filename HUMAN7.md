# Human language in FormaCAD Gen-7

Two training paths serve different purposes. The public experiment uses historical CAD documentation to suggest a question after parsing fails. The private path trains the [multi-feature transformer](WHOLE7.md) on a contributor's description paired with a reviewed editable request. **No new volunteer submissions were available.** The released multi-feature checkpoint uses synthetic supervision only.

## Public experiment

The optional adviser adds 83 passages from 11 [Open CASCADE Technology 7.5.0](https://github.com/Open-Cascade-SAS/OCCT/tree/628c0211d53c7fe1036a85e7a7b2b067c9c50f7a/src) headers to the [113 historical CadQuery passages](HUMAN5.md). The same character network, seed, optimization and hint thresholds isolate the change in training data. A held-out OCCT comparison adds 23 passages from five other headers spanning six operations.

| Evaluation | Keyword correct | Gen-5 top choice | Gen-7 top choice | Gen-5 correct hints / offered | Gen-7 correct hints / offered |
|---|---:|---:|---:|---:|---:|
| CadQuery, 28 | 26 | 23 | 24 | 18/21 | 18/22 |
| FreeCAD, 21 | 17 | 18 | 19 | 15/15 | 12/12 |
| OCCT, 23 | 14 | 21 | 21 | 15/15 | 15/16 |

Across these sets, incorrect offered hints rose from three to five. Keep the Gen-5 adviser as the default. To experiment, add `--intent-weights weights/human7.pt` to a Gen-7 proposal. The adviser cannot modify geometry or settle competing placements. These tests measure terminology recognition. They give no evidence about how often real users need a question.

### Provenance and reproduction

The [source pins](cadbench/human7_occt.json) identify exact file bytes, line spans, assigned operation families and splits. The [manifest](results/gen7/human/source.json) links the frozen Gen-5 sources and records the additions, file notices, hashes and individual decisions. The extractor removes documentation markers and folds whitespace. It never executes upstream code. File paths, hashes and normalized passages are disjoint across splits. Closely related passages and contributors can overlap. Some descriptions rely on the enclosing class for context. The release dates and notices support historical human origin. File creators may differ from the writers of individual comments. No authorship attestations were collected. Passage selection and labels are AI-assisted.

OCCT carries the [LGPL 2.1](results/gen7/human/LICENSE_LGPL_21.txt) with the [OCCT exception](results/gen7/human/OCCT_LGPL_EXCEPTION.txt). Retain applicable notices with derived copies. The [CadQuery and FreeCAD provenance notes](HUMAN5.md) still apply. The report omits the passage text.

From the repository root, verification rebuilds the corpus, refits the network, checks weights within tolerance and compares all saved decisions.

```sh
git clone --branch 2.1 --single-branch https://github.com/CadQuery/cadquery.git runs/cq-history
py=.venv/bin/python
"$py" -m cadbench.human7 runs/cq-history --verify
"$py" -m unittest tests.test_human7
```

The verifier normally fetches pinned OCCT headers and two FreeCAD files. For an offline run add `--occt /path/to/OCCT-7.5.0 --freecad /path/to/FreeCAD-0.19`. To save a separate fit omit `--verify` and specify fresh paths for both `--weights` and `--output`.

## Can historical prose improve the program encoder?

We ran a separate transfer experiment on copies of both released transformers. In each of three paired seeds, two models learn to classify the same 196 historical passages into nine operations. Both train a spelling projection and a classifier. One also updates the transformer's self-attention encoder layers. All other original generator weights stay fixed. The experiment checks the changed weights and reruns autoregressive decoding on all 128 synthetic evaluation prompts after each fit.

The language input uses up to 84 lowercased alphabetic words. Each word receives a learned projection of normalized character features in 1,024 hash bins. Known tokens also retain their original embeddings. Mean pooling over unpadded encoder outputs feeds the classifier. Both conditions use identical initializations and shuffles within each seed, eight epochs, batches of 24 and AdamW. The learning rates are 0.004 for the new layers and 0.00015 for the shared encoder. No program examples enter this adaptation. Generation drops the spelling projection and classifier and uses the original program vocabulary.

The table gives mean correct counts over three seeds. Each seed uses the same held-out examples. The last two columns count exact programs before filtering and exact replayable requests surviving the evidence and confidence checks. They pool the 64 reserved orders and 64 wording cases. This experiment measures retention by request equality and does not rerun geometry. The frozen condition preserves every measured baseline pass and failure.

| Generator and encoder | CadQuery /28 | FreeCAD /21 | OCCT /23 | Raw /128 | Accepted exact /128 |
|---|---:|---:|---:|---:|---:|
| Small, frozen | 18.7 | 17.0 | 21.0 | 125.0 | 124.0 |
| Small, updated | 18.0 | 16.3 | 21.0 | 125.3 | 124.0 |
| Large, frozen | 18.0 | 17.7 | 19.7 | 127.0 | 127.0 |
| Large, updated | 18.0 | 18.0 | 20.3 | 126.3 | 126.0 |

Updating the large encoder gained one correct historical label on average across the 72 passages, while losing one accepted CAD program. The small encoder lost 1.3 labels on average and preserved the mean program count, with individual runs ranging from 122 to 125 accepted programs. The separate Gen-7 adviser classified 64/72 correctly. The experiment gives no clear reason to replace the released generators.

These are operation classification labels. The historical passages contain no supervision for complete program construction or argument placement. None of the adapted checkpoints is used for inference. The [small](results/gen7/human/joint-small.json) and [large](results/gen7/human/joint.json) reports contain individual labels keyed by passage hash and zero-based miss indices in the synthetic evaluation order. Three seeds on the same small tests give limited evidence about new authors or domains.

To repeat all twelve fits, use the same checkout and optional offline paths as above.

```sh
"$py" -m cadbench.human7_joint runs/cq-history --verify
"$py" -m cadbench.human7_joint runs/cq-history --weights weights/whole7_small.pt \
  --output results/gen7/human/joint-small.json --verify
```

## Collect paired descriptions and editable designs privately

1. Assign anonymous writer codes and layout families before collection. Keep writers, related layouts and ordered feature types separate across private training and test. Reserve the public held-out operation orders for evaluation. Choose some of those orders for private testing to measure transfer beyond the synthetic training orders.
2. Open the [offline contribution form](scripts/human7.html). Ask writers to describe an original part independently, before seeing model wording. Keep the original description unchanged. Exclude identifying, proprietary and third-party material.
3. A reviewer supplies the intended request object from a reviewed proposal or hand-built graph. Paste just the object under `request`, including the stock dimensions, feature array, optional relations and empty edits list. Use canonical Gen-7 names such as `f1_x` and `f2_diameter`. Verify nominal geometry, feature order, signs and behavior when a linked dimension changes. Ask the writer to check the pairing and confirm authorship, rights and the assigned use before downloading.
4. Keep files and trained weights private. Store test submissions separately. Never repurpose earlier evaluation-only data. The importer checks attestations, declared split, separation, duplicates, public Gen-7 training and wording comparisons, and a nominal OCCT build. Reviewers must check identities, consent, paraphrases and overlap with other benchmarks. The software cannot establish authorship or intent.
5. Training currently requires explicit, alignable language within the decoder grammar. Set aside unalignable training submissions for future annotation and track exclusions. Test descriptions may use unfamiliar wording. Refusals remain in the test denominator. Synthetic and private test sets may share operation orders. The report counts private tests whose order was absent from synthetic training.

Validate first. After review, use a fresh private output directory to refit from scratch on the same synthetic corpus plus the private training pairs. Test examples never enter the optimizer or vocabulary. Compare exact graph matches, wrong returns and refusals against the released standalone generator. Each private pair appears once per epoch, so a small batch may have little influence. Keep the counts private if they could identify participants.

```sh
py=.venv/bin/python
"$py" -m cadbench.human7_intake --train runs/private/train/*.jsonl --test runs/private/test/*.jsonl
"$py" -m cadbench.human7_intake --train runs/private/train/*.jsonl --test runs/private/test/*.jsonl \
  --reviewed --output runs/private/fit
"$py" -m cadbench.cad_request propose "$prompt" --mode gen7-whole \
  --whole-weights runs/private/fit/whole7.pt --output runs/private/proposal
```

The automated training smoke test uses synthetic fixtures and one optimization step. It checks the plumbing only. Prospective volunteer results should include the number of writers, excluded submissions and performance on independently designed layouts.
