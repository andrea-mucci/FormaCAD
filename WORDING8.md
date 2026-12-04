# How FormaCAD handles unfamiliar descriptions

The [comparison](results/gen8/wording8.json) runs three parsers on the same 186 prompts. Gen-7 supplies the baseline. Integrated Gen-8 can retain older interpretations. Isolated Gen-8 uses the new reader with its evidence checks and geometry validation. The report records the selected route for every proposal.

## Results

| Cases | Gen-7 | Integrated Gen-8 | Isolated Gen-8 |
|---|---:|---:|---:|
| New conversational prose | 0/8 | 2/8 | 2/8 |
| New compact notation | 0/8 | 6/8 | 6/8 |
| New labelled mixed units | 8/8 | 8/8 | 8/8 |
| New controls blocked | 16/16 | 16/16 | 16/16 |
| New controls blocked with original verified | 8/16 | 11/16 | 11/16 |
| Earlier wording examples | 5/12 | 9/12 | 10/12 |
| Earlier controls blocked | 6/6 | 6/6 | 6/6 |
| Earlier synthetic requests | 128/128 | 128/128 | 40/128 |

Integrated Gen-8 gained eight new verified descriptions. Six gains came from compact notation. The earlier routes handled all eight labelled mixed-unit requests. Every parser blocked 14 new controls by refusing and two by asking. None gave a wrong direct answer on this suite. Separate [challenge cases](results/gen8/check.json) test whether a valid-looking program can silently omit an instruction.

On the earlier wording examples the integrated parser asked once where the isolated reader returned the correct graph. Keeping the earlier routes helps substantially on synthetic requests with explicit fields. Further work should measure whether people can resolve ambiguous readings efficiently and how often the reader misses links expressed across several sentences.

## What was held back

The [new probes](cadbench/wording8_cases.py) were written by a separate AI agent and frozen before that agent inspected the new reader. The model developer was asked to avoid these prompts during training. The runner pins their source digest. Treat future changes informed by this public set as development work.

Eight layouts each have three descriptions. One uses conversational prose, one uses compact drawing notation, and one labels dimensions in a mixture of millimetres and centimetres. Each starts with explicit plate dimensions. Bare values use the plate unit. Coordinates are feature centres relative to the plate centre. Repeated dimensions remain independent unless the wording links them.

Sixteen controls change one phrase of a complete request. They introduce missing values, conflicting choices, negation, impossible geometry or invalid references. Each control should block direct generation. A refusal counts separately from a blocking question. The paired score also requires the original valid request to succeed. A parser that refuses everything scores zero on pairs.

The overlap audit compares the 40 probes against both public multi-feature training generators. It checks normalized prompts and exact named programs including dimensions. It also reports how many of the 24 valid prompts use familiar operation orders. Neither training set contained any of the new normalized prompts or exact designs. The [additional overlap check](results/gen8/overlap.json) found that Gen-8 training covered every new operation order and seven of eight graph structures when ignoring dimension values. The 24 descriptions represent only eight designs and provide no evidence about independent human writers.

The other 146 cases rerun [Gen-7](GEN7.md). These include 128 synthetic requests, 12 known wording examples and six controls. The 12 examples informed development. The Gen-7 held orders label refers only to its own training split.

## What counts as a match

A valid request must produce a direct answer with the expected named graph, including editable links. The runner builds the original solid and a second solid with a distinct small change to every independent parameter. It compares each to the corresponding reference using the project's OCCT checks. Reference shapes come from the expected request through the separate oracle path.

A different graph counts as a wrong direct answer even if the original shape matches. In this case the report includes the original shape comparison and skips the edit because the parameter bindings may differ. A blocked choice never counts as a verified design. The benchmark measures whether controls were blocked. It does not assess question quality or whether a follow-up resolves the request.

## Reproduce

From the repository root with the local environment installed, run

```sh
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m cadbench.wording8 --jobs 3 > runs/wording8.json
cmp runs/wording8.json results/gen8/wording8.json
```

The [initial run](results/gen8/wording8-initial.json) preceded extra checks motivated by separate mutations of the demo request. To reproduce it, use a disposable checkout, run `git apply -R results/gen8/guards.patch`, rerun the same command and compare against the initial JSON. The checks left this entire report byte-identical. An independent run with the patch reversed reproduced it as well. Both runs used the same checkpoint.

The report stores fixture, input, training data and checkpoint digests. Every parser runs afresh and the runner recalculates geometry scores.
