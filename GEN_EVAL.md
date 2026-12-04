# Evaluating generated CAD relationships

The evaluation keeps historical geometry, language transfer, ambiguous requests and affine formulas separate. Many prompts reuse the same underlying design. Adding these groups into a single accuracy would overstate the evidence for generalization.

The primary records preserve the original segmentation and model checkpoint. A later segmentation revision followed inspection of historical errors. Use `--current` for that development comparison. Both runs use the same weights, prompts and targets. The published baseline predates the variant field and defaults to frozen.

## Historical regression

The [historical records](results/gen/scores.jsonl) use the [previous 696 designs](CONTEXT_EVAL.md) and 2,236 nominal and edited states. Each parser receives the prompt alone. The evaluator reruns the earlier whole-design model, the earlier explicit ranking control and the integrated generator. A rejected design fails. A pass requires the correct solid originally and under every prescribed edit.

The integrated parser includes routing, neural translation, explicit parent ranking and geometry validation. The score measures that entire pipeline. Distinguish prompts that actually invoke translation from prompts handled by the existing parsers. The returned proposal records the selected route and generated statements.

The separate routing control chooses the earlier explicit ranking result if any of the eight relative comparison words occurs in the prompt, and the checked CNN result otherwise. It uses the archived outcomes on exactly the same prompts. Gains and losses against this control help identify how much of the historical change comes from switching parsers alone. It has no learned relationship translator.

The evaluator verifies the digest of the previous evidence and the full historical trial definitions. It can reuse a geometry result within the same trial when both the proposed editable request and the ordered measurement bindings match a checked prediction. Any new accepted signature triggers fresh geometry for that trial. Historical refusals retain their own reasons. The `reused` count includes trials where no accepted prediction needs rebuilding. Use `--full` to force reconstruction across the entire historical comparison.

For this release a separate fresh geometry run also rebuilt both previous proposals on all 696 trials and checked their nominal and edited outcomes against the archived records. The generated pipeline needed four additional accepted signatures beyond those two controls. These were rebuilt as well. All pass flags matched. Refused prompts have no predicted solid to rebuild.

## Language transfer

The [language records](results/gen/language.jsonl) contain 240 prompts. Each starts from one of 16 reference requests, covering eight selectors in two boss orders on the same basic layout. Each request binds a pocket diameter to a separate hole and pocket depth to its parent height. The three independent edits change the shared diameter, adjust the height past the other boss, and move the supporting boss. The cut should continue following its original parent. All measurements are supplied explicitly before link instructions.

| Group | Prompts | What changes |
| --- | ---: | --- |
| original | 16 | Original controlled phrasing |
| stock_last | 16 | Move plate dimensions to the end of the operation list |
| mixed_units | 16 | Express selected lengths in centimetres |
| paraphrase | 16 | Earlier development descriptions |
| independent | 32 | Earlier independently authored phrases, already used in previous evaluation |
| fresh_selector | 48 | New descriptions of the intended boss, original link commands |
| fresh_links | 48 | Original selector, new wording for both links |
| fresh | 48 | Both new wording changes together |

An AI evaluator wrote the [fresh phrases](results/gen/blind.json) before inspecting the new training templates or model predictions. The evaluator knew the supported concepts, original syntax and earlier examples. The new set contains 24 comparison phrases and 16 link sentences. Both feature orders receive the same language. The three fresh groups are paired diagnostics. They reuse the same phrases, targets and edits. These are synthetic prompts with explicit feature numbers. There are no human submissions.

The evaluator supplied opaque phrase hashes for exact exclusion from translator supervision. This check does not exclude similar templates, synonyms or prior familiarity with the concepts. To reproduce the [exclusions](results/gen/exclude.txt), run `.venv/bin/python -c 'from cadbench.gen_eval import exclusions; print(exclusions(),end="")'`. The evaluator checks these hashes on every run.

The four methods are the earlier learned parent pointer, explicit ranking, the integrated generator and the earlier optional wording normalizer over the learned pointer. Each language pass requires the exact editable fields and links plus all four matching solids. An equivalent graph with different parameter names can fail this deliberately strict check. Nominal geometry and exact graph counts are recorded separately. References are checked against two construction routes that both use OCCT. Identical requests within a layout share solid checks. The 240 prompts therefore provide 16 sets of reference solids, with repeated wording tests against those references.

For the combined fresh group, the evaluator also hands the translator each isolated comparison and link sentence directly. A hit requires the intended selector or all six link fields, including the source type, factor and offset. This diagnostic bypasses phrase extraction and geometry checks. It includes sentences that the end-to-end parser may never reach after an earlier failure. The joint count requires all three translations in a prompt to match.

## Ambiguous or invalid requests

The [negative probes](results/gen/negative.jsonl) include tied and conflicting comparisons, negation, impossible references, nominal conflicts and conditions outside the grammar. The summary counts explicit rejections. Inspect returned proposals and review questions before interpreting these counts. For example, negation may express a valid alternative even when the positive grammar cannot represent it. This small diagnostic supplies no manufacturing safety guarantee.

## Reproduce

Run in the project root after CPU setup. Use a new output folder for each run. The verification mode checks evidence and checkpoint hashes, replays predictions and recomputes the summary from saved geometry outcomes. It permits minor floating-point differences in model scores.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m cadbench.gen_eval --output results/gen --verify
.venv/bin/python -m cadbench.gen_eval --output runs/gen-comparison --jobs 4
.venv/bin/python -m cadbench.gen_eval --output runs/gen-rebuild --jobs 4 --full
.venv/bin/python -m cadbench.gen_eval --output runs/gen-current --jobs 4 --current
.venv/bin/python -m cadbench.gen_eval --output runs/gen-current --current --verify
```

See the [summary](results/gen/summary.json) for paired gains and losses against explicit ranking, model hashes, group sizes and refusal counts.
