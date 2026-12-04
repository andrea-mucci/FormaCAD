# Independent wording stress test

An AI evaluation author wrote [18 cases](cadbench/blind5_cases.py) after inspecting the Gen-4 syntax, without consulting the Gen-5 training templates or composition cases. The script checks the input file hash recorded before running either parser. These are new requests from one plate family. Some use familiar canonical syntax. This small comparison cannot estimate accuracy for human designers or novel geometry.

| Task | Gen-4 | Gen-5 |
|---|---:|---:|
| Explicit instructions | 3/8 | 3/8 |
| Offer both requested alternatives | 4/5 | 5/5 |
| Refuse impossible requests | 5/5 | 5/5 |
| Total | 12/18 | 13/18 |

The [saved results](results/gen5/blind5.json) include all inputs, canonical wording, references, candidate requests and failures. Gen-5 gained the choice between top and bottom rim chamfers. Both parsers handled reordered rectangle dimensions, a grid and a bevel. Both refused the other five explicit requests, including “all the way through”, “underside outer perimeter” and “round off”. This points to vocabulary and sentence flexibility as priorities.

For an explicit request the selected editable request must equal the reference and have no blocking question. References come from executing the corresponding explicit Gen-4 wording through the regular geometry checks. This strict comparison covers parameter names, dimensions, links and edge treatments. It can penalize equivalent programs. It is not an independent CAD kernel check, and this suite does not export parts or test subsequent edits.

For a requested choice the blocking question must offer both exact editable requests. This measures availability of the alternatives. Some labels are still awkward. The axis question describes the second feature's X parameter instead of naming the X and Y pattern directions. A usability study should measure whether people can select the intended answer.

For impossible requests any parser refusal counts. Four examples involve profile containment, overlap or insufficient wall height. The fifth uses zero pitch. Gen-5 refused that one with a generic syntax message. A correct refusal does not guarantee a useful explanation.

Reproduce on the recorded revision with the checked-in weights.

```sh
.venv/bin/python -m unittest tests.test_blind5
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m cadbench.blind5 > /tmp/formacad-blind5.json
cmp /tmp/formacad-blind5.json results/gen5/blind5.json
```
