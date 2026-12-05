# Native Boolean history and masked operation prediction

This experiment recovers one ordered construction chain from the stored XML of a supported FreeCAD document. It can replay the recorded cuts and fusions directly. A separate experiment hides the Boolean labels and predicts one choice per known tool using a small transformer trained from scratch.

The model sees the ordered stock and tool measurements. It receives no operation labels, object names or reference STEP geometry at inference. The extractor still needs the actual chain structure and supported native operation types. This benchmark measures completion of missing labels given known primitives, order and dimension relationships. It cannot infer arbitrary history from a final mesh.

## Replay and edit

Use the [project environment](README.md) and a fresh output directory. These examples use the repository's synthetic [native demonstration](results/hybrid/demo/part.FCStd).

```sh
umask 077
python -m cadbench.history19 results/hybrid/demo/part.FCStd --output runs/replay19
python -m cadbench.history19 results/hybrid/demo/part.FCStd \
  --set Dimensions.Param_p3=6 --output runs/edit19
python -m unittest tests.test_history19
```

The output contains part.step and history.json. The report retains parameter values, primitive expressions, requested overrides, proposed operations and the operations actually used. Repeat the command with other literal parameter overrides to regenerate. Each run checks for a valid single solid and matching volume after STEP reimport. The source remains unchanged. Keep all derivatives private when inspecting private inputs.

The [static reader](NATIVE18.md) never executes macros or opens the source document in FreeCAD. CadQuery builds fresh solids from validated numbers. Use an isolated environment for untrusted inputs. Check rights, fit, feature intent and physical suitability independently.

## Supported documents

- One Dimensions variable set contains literal Param_ values. Parameters are scalars. Each expression must resolve to a length, including every primitive’s X, Y and Z offset. The restricted arithmetic interpreter supports references and simple unit arithmetic.
- The model starts with an unrotated box or complete vertical cylinder. Each of up to 32 steps combines the previous result with a fresh primitive through a Part cut or fuse. Boolean placements must be identity. Disconnected histories, shared tools, unsupported object types and unresolved links are rejected.
- Before applying any edits, the reader recomputes nominal offsets and dimensions and compares them with the cached values. Missing or stale fields fail extraction. This consistency check does not authenticate the document or verify the embedded BREP.
- Each replayed operation must change material in the requested direction and leave one valid solid. These checks cannot distinguish every plausible design. A partially overlapping tool can support both a cut and a fusion.

## Train and test masked completion

Generate the project-authored [hybrid fixtures](HYBRID.md) and native references first. The native stage requires [FreeCAD](FREECAD.md). Skip the first two commands if the verified run directories already exist.

```sh
make hybrid-data JOBS=2
make hybrid-native JOBS=2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m cadbench.history19_train \
  --requests runs/hybrid-data/requests.jsonl --native runs/hybrid-native \
  --output runs/history19 --workers 2
python -m cadbench.history19 results/hybrid/demo/part.FCStd \
  --weights runs/history19/model.pt --repair \
  --set Dimensions.Param_p3=6 --output runs/predicted19
```

Use trusted checkpoints only. The model projects eight geometry features per primitive into 32 channels, adds learned positions and applies two bidirectional attention layers with four heads each. Padding is masked. A two-class head scores each tool. Training uses seed 19, AdamW, 15 passes and batches of up to 64 designs. The trainer checks source identifiers, native hashes and disjoint train/test family labels. Use only project-generated fixtures in that directory.

Without weights, the CLI preserves stored operations. With weights, it predicts the nominal sequence once. Optional repair tries the opposite choice only if the proposed step fails geometry validation. It does no global search. Edits reuse the resolved nominal sequence and fail if it becomes invalid. Review every prediction. Original operation intent can remain ambiguous even after successful repair.

The generated summary separates operation accuracy, exact sequence matches, two simple baselines, repair counts and geometry matches. The held-out replay compares both Boolean differences and volume against digest-checked reference STEP states. In the synthetic run, the transformer and the tool-height rule both recovered all 432 test sequences. All 864 replay states matched. No repair was needed. This family distribution gives no measured advantage over the simple height rule. More ambiguous examples are needed before treating learned choices as reliable on external designs.
