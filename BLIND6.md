# Gen-6 independent wording comparison

An AI evaluation author familiar with Gen-4 and Gen-5 wrote [24 prompts](cadbench/blind6_cases.py) across six plate layouts without inspecting the Gen-6 transformer, normalization or clarification training templates. The author also developed the geometry feedback component. The evaluator checked canonical reference descriptions with the Gen-4 parser, then fixed a source digest before running any compared model on the challenge. This is a separate wording test within the development project. It has no independent human respondents. Familiar syntax and layouts recur.

The [runner](cadbench/blind6.py) gives only the prompt to each model. It compares the released Gen-5 parser, strict Gen-6 and full Gen-6 on identical cases. Canonical references are Gen-4 editable requests and include parameter names and dependencies. This comparison can penalize equivalent representations. It does not independently audit edited solids, language quality or response time.

* Twelve explicit cases require an exact request with no blocking question. They include positive controls in canonical wording, signed row and grid placements, mixed units, an elongated cut, a stepped opening and a linked midpoint.
* Six ambiguous cases require a blocking question with two differently labelled visible choices matching both references. Returning one valid interpretation or rejecting the prompt fails this task.
* Six invalid controls require refusal. A refusal can result from unfamiliar language, so this score alone does not establish geometric reasoning.

## Results

| Task | Gen-5 | Strict Gen-6 | Full Gen-6 |
|---|---:|---:|---:|
| Explicit requests | 8/12 | 5/12 | 8/12 |
| Required questions | 6/6 | 4/6 | 6/6 |
| Invalid controls refused | 6/6 | 6/6 | 6/6 |
| All cases | 20/24 | 15/24 | 20/24 |

All misses were refusals. No model returned a wrong design without a question here. Strict Gen-6 uses the whole-program route, including shared parsing and geometry checks. It refused the midpoint formula, elongated slot, stepped bore and the slot-axis and recess-depth questions that the earlier route could handle. Full Gen-6 used the whole-program route on five explicit matches and four successful questions. The earlier route supplied the other five positive matches.

Full Gen-6 matched Gen-5 on every pass or failure. Both refused the freely phrased descending column, drilled grid, midpoint and reverse row. Three of these four paired descriptions ask for pattern construction without the usual operation syntax. This test provides no evidence of improved overall language coverage on these prompts.

## Reproduce

From the repository root, use a fresh output file and compare the [published decisions](results/gen6/blind6.json).

```sh
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m cadbench.blind6 > runs/independent6.json
cmp runs/independent6.json results/gen6/blind6.json
.venv/bin/python -m unittest tests.test_blind6
```
