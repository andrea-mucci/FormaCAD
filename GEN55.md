# Gen-55 | One editable operation language

## Evaluation commitments fixed before training results

Use 192 original Gen-53 designs (64 each of single, compound and stepped stock, stream 5300000). Keep the original captures as an additional 0.10 mm anchor. Re-render those designs with randomized acquisition at 0.10, 0.30 and 0.50 mm. Use identical cases for all methods and both training sizes. Compare with the frozen Gen-53 route, and report the revised route separately. Gate A requires the fitted model to be within five percentage points of the original rules or better at 0.10 mm. Check both the original and randomized cameras. Complete success requires executable geometry, exact discrete features, every corresponding dimension and placement within 1 mm (angles within one degree), the prescribed signed stock edit and STEP reopen of both solids. This scripted edit checks execution and persistence only.

Use 96 held compositions (indices 5500002 through 5500097 inclusive, 32 per excluded pairing). Compare complete discrete operation multisets including stock, face, through status, pattern association and counts. Order independent machining operations by best corresponding dimensions for measurement. Retrieval cannot reproduce an unseen pairing verbatim. Its exact-match floor is structural. Gate B requires at least 80% executable and a ten-point exact-feature advantage over full training retrieval at each noise level. Require all three seeds for both raw and fitted predictions. Failed and refused attempts remain in every rate. Double from 100,000 to 200,000 once on failure and stop after that comparison. Do not select seeds or revise the test.

Gate C measures returned in-scope proposals at 0.30 mm separately from correctness. Report both the one-variable audit reconstruction and the randomized camera challenge. Gate D requires per-class false proposals with intervals. Gate E requires the existing suite. All data are simulated. Nothing here authorizes an edit.

## What changed

`python -m formacad propose views.npz weights.pt PRIVATE_OUTPUT` runs a single learned decoder followed by one generic fit. It writes both drafts and the objective to a private review folder. Add `--step-for-review` for a reopened fitted STEP. The command never approves a draft. The separate `reconstruct` command still runs deterministic rules. It does not silently substitute a learned answer on refusal. Neither path is suitable for unattended fabrication.

The [grammar](formacad/kernel/program.py) uses JSON instruction arrays with checked arity, ranges and order. Stock is a box, cylinder, regular polygon or two-tier coaxial revolution. Prismatic or cylindrical stock can have draft. Edge treatment selects the extreme top or bottom edges. Face-local cuts support flat blind, through, counterbore, countersink, drill point, rectangular pocket and slot operations. Linear repeats translate the seed. Circular repeats orbit its center with fixed cutter axes. Yaw is bounded to ±15°. The last operation places the midpoint. Importing the three previous schemas preserves the solid and expands repeated offsets. Shared names and design intent cannot be inferred from the resulting independent cuts. A valid syntax alone cannot guarantee a feasible boolean.

The [generator](formacad/data/programs.py) constructs each retained example independently. It checks a single valid OCCT solid and reopens STEP to compare shell count, Euler characteristic, bounds and volume before OCCT tessellation. These are persistence checks. They do not establish geometric uniqueness or physical accuracy. Sampling allocates 35% to centered cuts, 20% to multiple offsets, 15% to plain stepped revolutions and 30% to wider compositions. Polygon with slot, cylinder with rectangular pocket and box with countersink are withheld everywhere in training. The training distribution is intentionally biased toward the previous workloads.

Six registered orthographic views share a randomly oriented pose perturbation about world origin. Rotation magnitude is uniform over 0–2°, translation over 0–1 mm. Gaussian depth noise has a standard deviation sampled uniformly over 0.05–0.50 mm. Each view loses 2–15% of returns at the sampled rate, approximately one third around a random hit and the rest scattered. The paired noise sweep fixes the other draws. Shared pose, known scale and automatic framing remain simulator assumptions. External rays cannot identify sealed interiors.

The [network](formacad/models/program.py) combines six-view image patches, regional measurement descriptors, numeric tokens and an optional short byte hint. Two encoder and four decoder layers share width 256 and four attention heads. Parallel queries select operations, faces, counts and numeric pointers. A pointer copies the original scalar, so embedding precision does not quantize a supplied value. The 160 positions include camera-derived estimates, a ruler, angular candidates and space for eight supplied scalars. Geometric preprocessing and preferred pointer targets encode prior knowledge. The decoder supports fewer programs than the kernel, with at most three cut slots. Optional hints and supplied values are synthetic training aids. All reported comparisons use cameras alone. No human language performance is claimed.

The [fit](formacad/solvers/program_fit.py) perturbs continuous arguments, renders the program through the same kernel and compares blurred support and signed depth in all six views. Damped least squares with secant updates and a decreasing step search also fits two nuisance tilt angles. Only feasible improvements are accepted. The operation sequence, face, count and through status stay fixed. Incorrect topology cannot be repaired. Lower image error need not improve dimension accuracy.

The [training script](scripts/train_program.py) uses AdamW, batch size 256 and a warmup with late cosine decay. Each fresh initialization sees eight shuffled passes per arriving block, then two shuffled traversals of all blocks. Timing covers GPU training blocks including model setup and restoration. Data generation, preprocessing, waiting and evaluation are excluded. CUDA allocator peaks exclude desktop use and other processes.

## Reproduction

Set `D` to a fresh private directory outside version control. Use the locked CPU environment for OCCT and evaluation, and the locked CUDA environment for training. From the repository root run the following commands. The two generation and training processes can overlap with the training flag `--wait`.

```sh
umask 077
export PYTHONPATH="$PWD" TMPDIR="$D/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
mkdir -p "$TMPDIR"
p=.venv/bin/python
$p -m formacad.data.programs "$D/train" --workers 8
$p -m formacad.data.programs "$D/train" --verify
.venv-gpu/bin/python scripts/train_program.py "$D/train" "$D/cache" "$D/models"
score() {
  for arm in base 5501 5502 5503 gates tables; do
    "$p" -m formacad.eval.programs "$D/$1" "$arm" --count "$2" --models "$D/$3" \
      --panel "$D/panel" --train "$D/train" --workers 6 || return 1
  done
}
score first 100000 models
# Only if B fails, append once and initialize all three fits again.
$p -m formacad.data.programs "$D/train" --start 100000 --count 100000 --workers 8
.venv-gpu/bin/python scripts/train_program.py "$D/train" "$D/cache" "$D/retry" --count 200000
score second 200000 retry
```

Use a fresh score directory for independent replay. Existing arms resume completed cases. Keep the same sealed camera panel for paired comparisons. The [scorer](formacad/eval/programs.py) records per-case outcomes and conditional per-argument errors privately. It rejects mismatched panel or protocol digests across arms. The constant is an 80 × 80 × 36 mm box with a centered 25 mm through bore. The box comparator uses measured spans and midpoint with the same proportional bore. Retrieval searches all training examples by pooled signed depths, support and pitch, shifting only the camera origin. Frozen rules use the Gen-53 implementation from the archive. Revised rules are shown separately.

In the tables, each learned cell lists seeds 5501, 5502 and 5503 in order. Counts include every attempt. Executable means OCCT built a valid solid. Exact features require execution and matching discrete operations. STEP counts persistence alone, including the edited copy where requested. Complete adds feature and dimension agreement. XYZ span MAE is conditional on execution, with the executable column giving its denominator. Raw network and after-solver measurements describe their respective drafts. Comparisons across different return counts can be misleading. The three seeds reuse the same designs.
