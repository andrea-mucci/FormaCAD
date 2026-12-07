# When to request one more view

**Keep retrieval and manual review.** A new request model uses the first six depth images to decide whether a repeat might help. Recovering observations helped all six predictors on this panel. The network that labels cuts tied retrieval. A cheap acquisition rule came within one design of the learned request policy at the same image budget.

## Frozen release

The [release](formacad/data/recapture.py) contains 896 new editable synthetic designs with 2,240 circular cuts. The split assigns 576 designs to training, 128 to validation and 192 to testing. Each split balances square and cylindrical stock, two and three vertical cuts, and missing strip widths of 0, 4, 8 and 12 pixels. Each design has a randomly rotated layout. The missing strip, when present, removes depth and validity along one image axis on either the upper or lower view. No strip coordinates or nominal features enter prediction.

OCCT builds and tessellates each solid. The simulation uses automatic framing and one shared registration perturbation of 0.2 mm and 0.5 degrees. It records six initial images and two candidate single-image repeats. Each repeat samples fresh 5% dropout and 0.10 mm depth noise without the strip. Exactly one image changes for a requested action. The retake assumes the outage clears and the camera remains registered. Neither physical occlusion nor motion is represented.

The program digest and split were fixed before scoring. The release checks normalized profile collisions against both preceding compound releases, prior compound fixtures and the layout transfer panel. It verifies record hashes, reference programs, valid masked rays and distinct observations. All views stay with their design. Similar parts remain possible. This is another draw from the same family. Reserve fresh designs before tuning.

## What was learned

A deterministic direction rule picks the axial image with the largest gap. It counts returns in the opposite image along empty scanlines with at least 12 corresponding returns. It takes the larger total across row and column orientations. Ties favor the upper image.

The [request model](formacad/models/view_request.py) predicts the change in complete depth-rule success if that image is replaced. Supervision uses the difference between two binary scores on training designs, retaining failures and regressions. Its 29 inputs describe gaps, proximity to detections, region count, depth margin, pitch and extrema of the region features. A 16-unit tanh hidden layer and scalar output give 497 parameters. One CPU fit used seed 4801, full-batch AdamW at 0.01 and 300 epochs. Minimum validation squared error selected epoch 291. The strict threshold of 0.07674 limits requests to at most half of validation. It is neither a probability nor a test quota. There is no automatic edit action.

The [study](formacad/eval/recapture.py) leaves both 17,572-parameter [cut classifiers and their controls](VISIBILITY.md) frozen. Each column shares its acquisition decisions across predictors. In particular, even retrieval consumes learned requests in that column. The severity control ranks the initial gaps offline and receives the same total number of requests as the learned policy. It uses no labels. The any-band rule repeats whenever the gap score is positive. Two additional controls are exploratory. After noticing more upper requests, we evaluated upper gaps alone and upper gaps first followed by severity at matched cost. These controls need independent confirmation.

## Results

Every design counts. Exact success requires complete one-to-one XY association within 2 mm and all through and counterbore flags. Unissued predictions and spatial failures count as errors. The modal sequence also requires the right length. Rows e and f pool two fits on the same 192 designs. Column headings give acquisition strategy and additional images.

| Rung | Initial 0 | Severity 108 | Learned 108 | Any band 144 | Exploratory upper 74 | Exploratory upper first 108 |
|---|---:|---:|---:|---:|---:|---:|
| a · Training mode | 4/192 | 6/192 | 6/192 | 6/192 | 6/192 | 6/192 |
| b · Radius and rear mask | 106/192 | 133/192 | 137/192 | 139/192 | 124/192 | 132/192 |
| c · Region retrieval | 164/192 | 190/192 | 192/192 | 192/192 | 190/192 | 191/192 |
| d · Depth rule | 154/192 | 186/192 | 188/192 | 189/192 | 180/192 | 187/192 |
| e · Raw network on detected regions | 328/384 | 380/384 | 384/384 | 384/384 | 380/384 | 382/384 |
| f · After solver with learned tie-break | 316/384 | 374/384 | 376/384 | 378/384 | 366/384 | 374/384 |

**Detection.** Initial views supported complete spatial matching on 167/192 designs. Three lacked an issued region prediction. The equal-budget severity rule reached 190/192 matches. Learned requests and repeating any band each reached 192/192. A first diagnostic counted only matches compatible with the modal sequence length. The corrected spatial count uses the depth rule, which emits one label per region for every supported count. Exact signature scoring is unchanged.

**Raw network.** Each fit improved from 164 to 192 correct designs after 74 upper and 34 lower requests. The gain was 14.58 percentage points with a paired 95% interval from 9.90 to 19.79. The advantage over equal-budget severity was 1.04 points with interval 0 to 2.60. Both fits beat b and d and tied c in each arm. Repeating every detected gap reached the same result using 36 more images. Only 28 of 108 learned requests changed failure to success for each fit. A perfect observed score leaves substantial uncertainty outside this narrow simulator.

**After solver.** The learned tie-break with learned acquisition passed 376/384 attempts, matching the standalone depth rule proportion. The standalone depth rule recovered 34 designs and lost none. Four remained wrong even after all associations matched.

**Risk.** Initially, 14.06% of raw network predictions were wrong at half coverage. After learned acquisition, none were wrong there. Confidence curves retain ties and count issued mismatches as errors. They describe proposed signatures only. The private summary also reports matched genus, missing predictions, per-fit totals, paired transitions and comparisons. Intervals resample designs 10,000 times with both fits and all observations paired. They condition on the fitted models and the chosen offline budget. No dimensions, operator intent or edit safety were certified.

## Reproduction and review

Use the [locked environment](REPRODUCTION.md). Set ORIGINAL and EXPANDED to the private compound and visibility study roots respectively. Set PRIVATE to a fresh external root. All captures, local fits, manifests and evidence stay outside version control.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.data.recapture "${PRIVATE:?}/data" --workers 4
set -- "${ORIGINAL:?}/data" "${EXPANDED:?}/data" "$EXPANDED/study" "$PRIVATE/data" "$PRIVATE/final"
python -m formacad.eval.recapture "$@"
python -m formacad.eval.recapture "$@" --verify
python -m unittest discover -s tests -p test_recapture.py
```

Replay validates releases, loads restricted checkpoints, recomputes actions and checks evidence and summaries. Use a fresh output directory to refit. The command below accepts a camera-only six-view archive in the [opposing frame](OPPOSING.md). It suggests manual review or a repeat of one axial image. Use the optional [replacement check](RETAKE_STRESS.md) to flag inconsistent images. Verify the frame independently before using a replacement.

```sh
python -m formacad.cli.request_view "${OBSERVATION:?}" "$PRIVATE/final/request.pt" "$PRIVATE/data/manifest.sha256"
```
