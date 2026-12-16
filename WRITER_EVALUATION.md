# Private writing study

Use this opt-in study to test how FormaCAD handles requests written by people who have not seen the model or its examples. Each person describes six designs in English, using their own words. The offline page has no server, account, tracker or network dependency. It asks for no name. It stores nothing automatically. Only the writer can download a response.

**Keep every file local, outside Git and outside any synced folder.** The writer consents only to local evaluation and aggregate reporting. Never train on these requests, publish quotations or send them to a remote service, including a GPU worker. Free text and form codes can identify someone. Treat them as private even after removing names.

## Give each volunteer one blank form

From the repository root in the pinned CPU environment, choose a fresh private destination. This example creates four forms.

```bash
umask 077
STUDY="$HOME/.local/share/formacad/writers-67"
.venv/bin/python -m scripts.design_writers export "$STUDY" --writers 4
.venv/bin/python -m scripts.design_writers status "$STUDY"
```

Open `form-001.html` directly in a local browser. Use a different numbered HTML file for each person. Share only that file through an approved offline handoff. Keep `issued.json`, the other forms and the `responses` directory private. Preserve the generator version used for export. The file code binds the form to the exact ordered cards, and changing their generation will invalidate the return.

Before starting, agree on who will review the responses, the retention period and a private way to request withdrawal. Do not show participants example prompts, outputs, scoring labels, project documentation or any other writer’s requests. They may close the page at any time. To participate they complete all cards, affirm independent English authorship and local evaluation consent, then select **Download private JSON**. The resulting `formacad-response.json` stays on the device until handed back privately. Keep the form code from the file if withdrawal may be needed. Delete extra copies.

## Check and import a response

Before viewing model predictions, use an offline text editor to check that the return is voluntary, contains no personal or proprietary information and matches the corresponding card order. Check that the writer kept the measurements and features, including any omissions. The controls record self-attestation. They cannot verify authorship, language, identity or fidelity. If a form cannot be used, record an aggregate exclusion reason. Avoid editing anyone’s words or filtering by model success.

Place the return outside Git on the organiser’s private machine. Replace the first line with its actual local path.

```bash
REPLY="$HOME/Downloads/formacad-response.json"
chmod 600 "$REPLY"
.venv/bin/python -m scripts.design_writers ingest "$STUDY" "$REPLY"
.venv/bin/python -m scripts.design_writers status "$STUDY"
```

Ingestion accepts an issued code once, with both affirmative checks and six distinct short answers. It rejects unexpected fields, duplicate JSON keys, links, email addresses and unsafe file modes. It writes one owner-only copy under `responses/`. The command prints counts or a diagnostic, never answers or form codes. Remove the original download after confirming import. For withdrawal, delete the matching `responses/<packet>.json` using the code in the returned file, delete any other copies and recompute pending totals.

## Interpret the results

The generator shuffles four complete cards, one with a missing measurement and one with an unsupported feature. It samples operations and dimensions independently of the prompt generators. One length on every card has three decimal places to reduce overlap with synthetic designs. It validates every base program and builds each complete target using the local CAD kernel. Missing and unsupported cards rotate across families every four forms.

| Group | Cards per writer | Reference |
|---|---:|---|
| `positive` | 4 | Exact operations and source values, one each for plate, ring with seat, planter and shaft assembly |
| `missing` | 1 | Withhold the draft because a required value is absent |
| `unsupported` | 1 | Withhold the draft because the requested feature is outside the construction language |

For local evaluation only, `scripts.design_writers.load(STUDY)` returns rows of `(writer_key, text, target, group, family)`. The key is stable within a form. Each target is a `Program` or `None` for the two clarification cases. Do not print, save or upload these rows. Count an empty collection as unmeasured. Keep all six requests from a writer together when estimating uncertainty. Report aggregate coverage, exact matches and wrong drafts separately for complete and clarification cases. Avoid small breakdowns that could reveal individual responses. The cards supply vocabulary and dimensions, so results measure prompted descriptions of specific designs. They do not establish open-ended design ability.

## Run the private benchmark

Use the trusted Gen-66 model directory and the complete local Gen-67 model directory with its calibrated `review.json`. Run the following in the CPU environment, with network access disabled if desired.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers "$STUDY" "$GEN66" "$GEN67"
```

The scorer prints aggregate counts only. No forms means **unmeasured**. To avoid reporting individual results it withholds scores until four complete forms are present. This reporting minimum does not establish statistical power. The protocol compares four deterministic controls, both model generations before and after individual review, and the locked Gen-67 vote. Never tune the review rule on this set.

Each complete request needs the exact graph, and each incomplete or unsupported request needs a refusal. An input over the tokenizer limit is a failure in either group. The two vocabulary reports give unknown-token rates over parsed requests only, with input failures counted separately. Intervals use 2,000 resamples of whole forms, treating each form as one person. Ensure each person receives only one. Report the total forms issued, returned and excluded independently. Keep the aggregate output private until a disclosure review. In particular, avoid publishing differences between successive reports that would isolate one new writer.

### Compare Gen-67 and Gen-68 on the same responses

Keep the existing study directory and card generator. The original forms work for this comparison. Give each volunteer one form, and verify that the consent and retention terms still permit local evaluation. Use a single frozen set of accepted responses for both generations. Keep it separate from model selection, calibration and training.

Set `GEN67` and `GEN68` to the two trusted local model directories. Each needs its own three checkpoint files, matching verification records, `release.json` and calibrated `review.json`. Run the following on the local CPU.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --bindings "$STUDY" "$GEN67" "$GEN68"
```

With `--bindings`, `previous` and `previous_review` refer to Gen-67. The corresponding Gen-68 results are `network` and `review`. Each counts three predictions per request. The four controls use the Gen-68 tokenizer and synthetic release. The two lexicon records follow the model directory order. Each generation uses its own tokenizer, review checks and locked voting rule.

Compare `previous_consensus` with `consensus` for one decision per request. The `paired_consensus.exact_rate_change` field gives the Gen-68 exact rate minus the Gen-67 exact rate as a fraction. Multiply by 100 for percentage points. The interval resamples paired differences across writers. A positive change on `complete` means more exact graphs. On `negative` it means more correct refusals. An input rejected by only one tokenizer still counts against that generation. The same four-form minimum and privacy restrictions apply. Without the flag the original Gen-66 versus Gen-67 comparison remains available.

### Compare Gen-68 and Gen-69

Keep the same local-only study and consent conditions. Set `GEN69` to the verified directory with the three v5 checkpoints, release, metrics and locked review policy. Use `GEN68` for the previous calibrated directory.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --relations "$STUDY" "$GEN68" "$GEN69"
```

Here `previous_consensus` means Gen-68. The paired change is Gen-69 minus Gen-68. Both use three votes. Two additional retrieval controls read direction alone and direction plus fit convention. This comparison still requires at least four completed forms for reporting. Reusing the same forms makes results paired across versions. It supplies no new independent writers.

### Compare Gen-69 and Gen-70

Use the same local-only study and consent conditions. Point `GEN69` and `GEN70` at verified calibrated directories with the release, three v5 checkpoints, training records and review policy for each generation.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --scope "$STUDY" "$GEN69" "$GEN70"
```

The paired change compares the Gen-70 vote with the Gen-69 vote on the same requests. Both require agreement across three models. The minimum of four complete forms still applies. Synthetic challenge cases never contribute to the writer count. Do not copy any response, study manifest or model directory to a training worker or Git.

### Compare Gen-70 and Gen-71

Use the same study directory, the verified Gen-70 directory and the calibrated Gen-71 directory. Keep the single-seed control out of the study. Use the same frozen returns for both systems and the existing four-writer reporting minimum. Each writer should receive only one previously unassigned form. Reusing an earlier form does not create another independent volunteer.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --grounding "$STUDY" "$GEN70" "$GEN71"
```

Both votes use the same reviewer. The vocabularies and calibrated thresholds may differ. The writer study evaluates draft correctness and refusal. It has no annotation of where each phrase begins and ends. Keep the forms, text, hashes and individual reports off the worker and out of Git.

### Compare Gen-71 and Gen-72

Use one frozen collection of independent returns and the calibrated model directories. Keep project-author feedback in a separate private collection. Use fresh form codes for new volunteers. A project contributor who has already seen examples cannot count towards the four independent writers.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --amendments "$STUDY" "$GEN71" "$GEN72"
```

The scorer counts requests over the 192-token limit as failures. Preserve the submitted wording. Do not truncate a response, ask for a shorter version after seeing a score, or copy text into training. Report only aggregate results from a sufficiently large independent set.

### Compare Gen-72 and Gen-73

Use the same frozen independent forms, with one return per independent writer. Exclude project-author responses. Keep the Gen-73 release receipt with the three calibrated main checkpoints. The earlier Gen-71 files have the same seed numbers. The Gen-73 control is ineligible for voting.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --retention "$STUDY" "$GEN72" "$GEN73"
```

With fewer than four eligible writers, report only the collection status. The separate synthetic length challenge cannot establish how real writers describe parts.

### Compare Gen-73 and Gen-74

Keep the same independent forms, writer exclusions and local consent requirements. Set `GEN73` and `GEN74` to separate, verified main model directories. Both use seeds 7100 through 7102. Only Gen-74 has the piece inventory in its receipt. Neither whole-word control directory qualifies as a main model for this comparison.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.score_design_writers --subwords "$STUDY" "$GEN73" "$GEN74"
```

With fewer than four eligible independent writers the comparison stays closed. Keep individual responses, identifiers and model artifacts local.
