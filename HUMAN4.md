# Human language in FormaCAD Gen-4

Gen-4 uses historical contributor-written CAD prose to train a small **clarification adviser**. Its only job is to suggest a follow-up question when an interpretation fails. It cannot choose geometry or authorize export. The released segmentation and CAD generators received **zero new volunteer descriptions**. A separate offline workflow accepts original training contributions when available.

## Public training evidence

The source is [CadQuery 2.1](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f), released in February 2021. The [manifest](results/gen4/human/source.json) identifies each source span, Git attribution and origin commit, file and text hashes, corresponding CAD method and line, assigned class and split. Line history traces to twelve commits from 2013 through 2020. This dated history, named contributors and code context support treating the prose as human-authored. Git records who last changed a line and cannot prove who composed each word. No new author attestation was obtained.

* **Text** comes from comments and docstrings. The extractor strips comment markers, item numbers and surrounding quotes, joins lines and preserves wording and spelling. It never executes upstream Python.
* **Labels** are AI-assisted annotations of the intended operation, checked against a matching method call in the enclosing test or script. These are weak labels. A sentence may describe more than one operation. The original contributors did not assign FormaCAD classes.
* **Training** uses 36 excerpts from [test_cadquery.py](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/tests/test_cadquery.py). No synthetic training rows are mixed into the public adviser.
* **Evaluation** uses 28 distinct excerpts from 14 [example scripts](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f/examples) and [test_workplanes.py](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/tests/test_workplanes.py). Files and normalized strings are disjoint. Authors, operation vocabulary and underlying ideas may overlap. The four scripts used in the seven-design transfer benchmark are excluded. Some tutorial designs are familiar from importer development.
* **Rights** follow the pinned repository's [Apache 2.0 notice](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/LICENSE). The [original license and copyright notice](results/gen4/human/CadQuery-LICENSE.txt) accompany the derived model and attribution manifest. The selected files contain no separate license declaration. The redistributed material consists of metadata, assigned labels, scores and trained weights. Reconstruct the normalized excerpts locally from Git. The license notice applies to this source material and does not license the rest of FormaCAD.

## What the score means

A network maps hashed character sequences of length three through five to 4,096 inputs, 32 hidden units and nine operation classes. It trains for 80 full-batch steps from a fixed seed. A single class can suggest a predefined question about a hole, extrusion, mirror, fillet, chamfer, shell, loft, revolution or sweep. A suggestion needs a score of at least 0.55 and two distinct five-character sequences associated exclusively with that class in training. The score is uncalibrated. A question about an operation does not imply support for building it.

| Test on historical prose | Result |
|---|---:|
| Always predict the most frequent training class | 7/28 correct |
| Highest-scoring predicted class | 22/28 correct |
| Suggestions offered | 21/28 |
| Intended operation matched among suggestions | 19/21 |

The remaining seven abstained. Two offered hints had the wrong operation. Chamfer has training examples but no separate test example. The test does not measure clarification usefulness to people, conversational ability or end-to-end CAD accuracy. Keep human evaluation-only studies separate. Their permissions exclude training.

## Reproduce the public adviser

Use the project Python environment and a full checkout for line attribution. The extractor reads the pinned Git objects regardless of the working tree.

```sh
git clone --branch 2.1 --single-branch https://github.com/CadQuery/cadquery.git runs/cq-history
py=.venv/bin/python
"$py" -m cadbench.human4_source runs/cq-history --verify
"$py" -m unittest tests.test_human4
```

Verification reconstructs the input metadata, refits the classifier, compares weights within floating-point tolerance and checks the released decisions. Omitting `--verify` replaces the public weights and report unless you supply separate `--weights` and `--output` paths.

## Collect original descriptions privately

Open [the self-contained contribution form](scripts/human4.html) locally. Choose one operation or mark the starts of successive operations in a complete plate description. In the second task, preserve the natural wording and insert a vertical bar immediately before each new operation after the first. The labels supervise boundaries only. Supply explicit dimensions in each operation. Put related variants under the same layout code. Use one stable anonymous alias per writer. Invite independent human wording without model assistance and keep proprietary or identifying information out.

The form transmits nothing. Each download contains one JSONL record. Contributors attest authorship, rights and consent to **private local training and evaluation**, with anonymous aggregate reporting only. Changing content resets the confirmations. Self-attestation requires review. Never relabel prior evaluation-only responses, generated text or test fixtures as training submissions. Keep replies and private weights outside version control, shared archives and public model releases.

Before collecting, assign distinct authors and layout families to training and test. Review labels, provenance, duplicate paraphrases, separation from existing benchmarks and suitability of the examples. Use one task per run. The importer rejects incorrect permissions, malformed records, repeated normalized wording, shared aliases or layouts across splits and unrepresentable boundary annotations. It cannot verify identities, semantic correctness or geometry from boundary labels.

```sh
py=.venv/bin/python
"$py" -m cadbench.human4_intake --train runs/private/train/*.jsonl --test runs/private/test/*.jsonl
"$py" -m cadbench.human4_intake --train runs/private/train/*.jsonl --test runs/private/test/*.jsonl \
  --reviewed --output runs/private/experiment --repo runs/cq-history
```

The first command validates only. The second writes a new private checkpoint and aggregate before/after counts. For intent, the trainer mixes authorized private rows with the public training subset. For segmentation it fine-tunes the existing tagger for four epochs with a fixed vocabulary, and the repository argument is unnecessary. Compare against the original on held-out writers and layouts. Test regressions separately before considering local deployment. No public checkpoint changes automatically.

For local inference, add `--segment-weights runs/private/experiment/segment.pt` or `--intent-weights runs/private/experiment/intent.pt` to a `cadbench.cad_request propose` command with `--mode gen4`. Each flag replaces only its corresponding component for that invocation. Use local paths you control. Do not publish private checkpoints, per-person results or small aggregates that can identify a contributor.
