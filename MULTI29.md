# Gen-29 multimodal channel editor

This optional experiment joins instructions, point samples and depth measurements in one transformer. It edits the [Gen-28 fluted recipe](ORGANIC28.md). It requires a known source recipe and its matching synthetic observations. The main reconstruction pipeline runs independently.

## Run an edit

Use the project Python environment, a trusted local checkpoint and a fresh destination. Keep records, checkpoints and generated files private. Review every proposed edit before using it.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.organic28 --output runs/fluted --count 1024
python -m cadbench.multi29 benchmark --root runs/fluted --output runs/editor29
part=runs/fluted/shape-000000
python -m cadbench.multi29 edit --weights runs/editor29/compact-2901.pt \
  --record "$part/record.json" --observations "$part/observations.npz" \
  --instruction "open all channels" --output runs/edit29 --step
python -m cadbench.multi29_step --weights runs/editor29/compact-2901.pt \
  --output runs/editor29-step
```

Read `decision.json` first. An accepted proposal writes a new editable record, observations for another turn and a checked STL. The optional STEP export builds periodic cubic walls from matching perimeter samples at nine heights, caps blind wells and sews the faces. It reopens the solid, checks validity and shell genus, and rejects a volume difference of 5% or more against the triangulated recipe. The smooth surfaces approximate that mesh. Check local shape, wall thickness and printability separately. The recipe retains edit history only through the separate before and after records.

The four actions open all wells, close all passages, open the next well or close the last passage. Channel order follows the recipe around the base. Opening a well removes its floor. Closing a passage restores the shared floor fraction. Every other recipe parameter stays fixed. Unknown tokens trigger a question. Empty or overlong instructions fail validation. Familiar words can still combine into a misunderstood instruction. Avoid relying on the model for unconstrained language.

## Model and checks

The input contains a summary token, five observation slots and up to twelve word tokens. Observation features include horizontal interior samples from oriented points, vertical density, view coverage, visible openings and up to three mouth regions extracted from the top depth plane. Each mouth supplies evidence such as a flat interior patch or missing pixels along the line of sight. This representation assumes accurate upright registration and flat floors. Depth is summarized before attention. Reference triangles and recipe parameters are excluded from the neural input.

Four attention heads per layer mix all available tokens. The compact model has width 32 and two layers. The larger model has width 96 and four layers. Both predict the requested action, target number of passages, source channel count and source passage count. Supervision sums four cross-entropies. Each fit starts from random weights and uses AdamW, cosine decay, gradient clipping at 1, dropout 0.05, batches of 64 and 500 updates. Initial learning rates are 0.002 and 0.001 respectively. Size and learning rate change together. Both sizes receive the same sampled examples within each seed.

An edit requires predicted source counts to match the recipe. The predicted target must also agree with the requested operation applied to those counts. A no-op, impossible operation or inconsistent prediction asks for clarification. The command checks the recipe fingerprint and exact regenerated measurements before inference. Cross-platform differences can require regenerating both together.

## Evaluation design

Training crosses 1,024 generated designs with 20 project-written phrases. Two disjoint groups of 64 new designs use either familiar flute counts or nine and ten flutes. The loader rejects repeated normalized mesh fingerprints across these groups and training. Each group sees five familiar phrases and five withheld word combinations. All words were present in training. The groups share one generator and the wording comes from the project. No human-authored or independent real-world language was tested.

Each condition in the [full results](results/gen29/multi.json) covers 320 correlated trials. The action score measures intent. The raw target score includes requests that should trigger questions. The guarded edit score credits an exact final recipe even if a different action reaches the same state. Each distinct proposal is rebuilt as a mesh and checked for manifold connectivity, winding, positive volume and expected genus. The separate [STEP check](results/gen29/editor_step.json) exercises the full export command on a smaller subset.

The two controls use nearest training phrase by binary word cosine similarity, resolving ties in action order. One estimates passages from observed mouths without a repeated depth plateau of at least three pixels. The other reads exact source counts from the available recipe. Both use the same edit guard. Masking text, all geometry or just points at inference tests sensitivity to those inputs. These interventions retain the recipe guard and introduce missing inputs absent during training.

## Measured performance

The most demanding planned comparison changes both flute count and phrasing. Of 320 trials, 162 require a geometry change. The remaining 158 ask for an ambiguous or infeasible operation. Correct edits, wrong edits and missed edits describe the 162 feasible requests below. All methods asked on the other 158.

| Method | Correct edits | Wrong edits | Missed edits |
| --- | ---: | ---: | ---: |
| Word matching and observed counts | 100 | 16 | 46 |
| Word matching and exact recipe counts | 145 | 17 | 0 |
| Compact, seed 2901 | 114 | 0 | 48 |
| Compact, seed 2902 | 98 | 0 | 64 |
| Large, seed 2901 | 134 | 0 | 28 |
| Large, seed 2902 | 124 | 9 | 29 |

Scaling from 19,698 to 306,930 parameters increased correct edits for both seeds. The second large fit also made nine incorrect edits. Keep this editor opt-in and review its proposed passage count. Two seeds and five withheld phrases give limited evidence about broader language transfer.

For the first large fit, hiding points reduced correct edits from 134 to 79. Hiding all geometry left 11 correct edits and hiding text left zero. This suggests that the model uses both observations and wording on this task. It also relies on the explicit source check. The rule with exact recipe counts recovered more requested edits and made more mistakes. A next experiment could combine a learned intent estimate with exact recipe execution and calibrated questions.

Across all comparisons, 234 distinct proposed meshes passed the rebuild checks. On the first 12 higher-flute shapes, the compact seed 2901 model received one reworded request per design. Each request opened all channels unless all were already open, in which case it closed them. Ten proposals reopened as valid smooth STEP solids with the requested tunnel count. The largest absolute volume difference from the edited mesh was 1.01%. Two requests triggered questions. This subset tests export and shares shapes with the main evaluation.
