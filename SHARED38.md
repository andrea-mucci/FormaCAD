# Shared training for occupancy, language and editable geometry

[Gen-38 overview](GEN38.md) · [Spatial fusion](FUSION38.md) · [Channel editor](VIEW38.md)

## What shares weights

One checkpoint accepts registered oriented points, axial depth images and a short English channel edit. The spatial transformer produces 128 point and depth tokens. Three learned queries attend to those tokens. A projection places their summaries into the three unused oblique-camera slots of the axial editor. The editor also retains its point and axial measurements. Its attention mask keeps the source reconstruction independent of wording. It predicts the source channel state, lobe count, nine continuous dimensions and an edit intent. The spatial decoder predicts a separate 32³ material field from the same representation.

Real and procedural examples supervise material occupancy. Only procedural examples supply a recipe and an edit. This prevents assigning an invented construction history or human request to a downloaded object. The edit gradient reaches the spatial transformer through cross-attention. A regression test checks that path directly. Another verifies that real occupancy gradients reach the same encoder without updating the language head.

General organic inputs belong on the [field route](FUSION38.md). This joint recipe decoder assumes an aligned fluted part with one to three canonically ordered channels. It cannot recover arbitrary sketches or feature references. The tool planner remains separate. The general field and parametric draft can disagree, so inspect both.

## Training

Start with one topology-supervised spatial model and one acquisition-trained editor. Keep the small local occupancy prior frozen. Update the spatial network, cross-attention and editor together. Each of 800 AdamW steps draws two procedural examples and one real example with replacement. The real capture condition varies. Procedural inputs use the initial three views without an underside image. They are the first 384 training designs from the acquisition study. Reusing these shapes adds aligned supervision without increasing the distinct shape count. Check the parent archive hashes, split identities and observation equality before fitting.

The loss adds spatial occupancy, Dice and local Euler terms to 0.2 times the joint editor objective. Initial learning rates are 0.00015 for spatial weights, 0.001 for the new attention and projection, and 0.000025 for the editor. Use cosine decay and clip the gradient norm at one. The host cache stores procedural field features at half precision during training. The network computes in single precision. No external pretrained language model or remote training service is used.

## Reproduction

Prepare the private [fusion dataset and study](FUSION38.md) and [paired views](VIEW38.md) first. Use trusted local inputs. Keep all derivatives, checkpoints, real metrics, source credits and evidence private. Run once per parent pair with a fresh output directory. The second pair uses spatial seed 3802, editor seed 2902 and training seed 3802.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
g=.venv-gpu/bin/python
"$p" -m cadbench.shared38_data --output runs/paired38
"$g" -m cadbench.shared38_train --dataset "$DATASET" --paired runs/paired38 \
  --field "$STUDY/3801-topology.pt" --editor runs/models38/view-2901.pt \
  --views runs/views38 --seed 3801 --device cuda --output runs/shared38
"$p" -m cadbench.shared38_eval --dataset "$DATASET" --paired runs/paired38 \
  --field "$STUDY/3801-topology.pt" --editor runs/models38/view-2901.pt \
  --weights runs/shared38/shared.pt --output runs/shared38/report.json
```

The evaluation compares both parents with the combined checkpoint. It also masks the learned tokens or cyclically swaps them between designs while retaining the original axial measurements. These interventions test sensitivity at inference. Compare with a separately trained disconnected model before claiming that attention caused a gain. The language metric uses raw top intent with deterministic feasibility checks. The acquisition model uses calibrated proposal decisions in its own study. Compare edits within each study.

## Generate and inspect

Supply points_mm, normals, center_mm, depth_mm, mask and pitch_mm in the registered observation archive. The reference mesh is unnecessary. Keep the axis-aligned base at zero in the procedural frame.

```sh
"$p" -m cadbench.shared38 --weights runs/shared38/shared.pt --observations "$CAPTURE" \
  --instruction 'open every channel' --step --output runs/shared-draft38
cat runs/shared-draft38/review.json
"$p" -m cadbench.topology38 runs/shared-draft38/field.npz --output runs/field-review38
# After inspecting the source, proposal and expected channel order.
"$p" -m cadbench.revise38 runs/shared-draft38 --confirm-through "$COUNT" --step --output runs/revision38
```

The parametric draft remains review-only even if the separate field converter succeeds. Unknown words or infeasible edits require clarification. Familiar words in unfamiliar combinations can still produce an incorrect proposal. Preserve the original observations alongside the draft. Its exported observations describe the rebuilt source.

## Procedural results

Each combined checkpoint has 1,288,716 parameters, including 1,282,059 trainable parameters. The table averages geometry over two fits on 192 held-out shapes. Edit totals pool 7,680 requests using 20 earlier test phrases. Correct proposals require the correct source counts and resulting through count. Questions include every predicted infeasible or ambiguous action.

| Condition | State accuracy | Volume IoU at 48³ | Correct proposals | Wrong proposals | Questions |
|---|---:|---:|---:|---:|---:|
| Editor parent | 84.90% | 80.00% | 3224 | 688 | 3768 |
| Shared, learned tokens removed | 84.11% | 78.67% | 3200 | 728 | 3752 |
| Shared, tokens from another design | 84.38% | 79.62% | 3224 | 712 | 3744 |
| Shared, paired inputs | 84.64% | 79.63% | 3232 | 696 | 3752 |

| Occupancy evaluation | Parent IoU | Shared IoU | Parent exact grid topology | Shared exact grid topology |
|---|---:|---:|---:|---:|
| Fluted designs | 97.33% | 97.69% | 81.25% | 90.62% |
| Earlier procedural families | 87.98% | 87.60% | 34.72% | 32.87% |

Occupancy uses a 32³ registered grid. Fluted designs use three axial views and noisy points. Earlier families use six capture conditions per shape. Exact grid topology compares component, tunnel and cavity counts to the rasterized reference. It can miss errors already present in that reference.

Keep the shared checkpoint experimental. Fluted grid topology improved, while earlier procedural topology and editable recipe overlap declined. Swapping the spatial evidence barely changed recipe overlap. The current decoder may rely mostly on the original axial measurements. Test a trained disconnected control and stronger spatial supervision before replacing the separate editor.
