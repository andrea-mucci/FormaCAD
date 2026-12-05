# Private learning from paired surface observations

Gen-18 can fit a small model to match an object's point cloud with three orthographic depth maps of the same object, even when the two observations have independent orientations. The reverse search uses the same model. This is an instance retrieval experiment. It cannot infer object names, recover design history, generate new surfaces or assess printability.

## Reproduce a local experiment

Use the project environment with the repository root on the Python path. Each input directory contains an [organic inventory](ORGANIC16.md) named `inventory.jsonl`, its source meshes and a completed Gen-16 build under `bounded/`. Supply only reviewed development pools eligible for private geometry learning. Keep the source attribution ledger and permissions with every run.

```sh
umask 077
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.learn18 \
  --prior runs/earlier-pool --dataset runs/new-pool \
  --families runs/shared-families.json --workers 3 \
  --output runs/local-fit
python -m unittest tests.test_learn18
```

Use a fresh output directory. Repeat either pool argument to add disjoint inventories. Omit the optional prior and family arguments when inapplicable. The family file maps asset IDs to extra shared family IDs. For example, two collections can each assign their own IDs to variants of a vase while sharing an additional family ID across both sources. The mapping adds connections and preserves existing ones. Choose it before evaluation.

The trainer requires reviewed acquisition and local-training decisions, train-pool labels and CC0 1.0 or CC BY 4.0 mesh labels. It rejects Printables and GrabCAD source strings in this experiment. Check actual rights, attribution, source identity, permitted acquisition and parent obligations separately. Metadata alone cannot establish these. The trainer checks the inventory digest, accepted provenance, original mesh bytes, topology and normalized fingerprints. It regenerates observations from accepted triangles. It never fits captions, private writing cards, held-out meshes or user-provided NPZ embeddings. Use trusted local manifests, keep them unchanged during the run and retain the source reviews.

The following outputs are private. A completed run has all three files.

- `split.json` records inventories, grouping, retained provenance, creator overlap and exact assignments. Paths are local. Changing the source directory can change the ledger digest.
- `model.pt` holds the learned parameters, training statistics and split digest. Review downstream rights separately before sharing any model or derived data.
- `summary.json` records both directions, baseline checkpoint hashes, totals and each rotated trial. A later rights change requires tracing affected inputs and rebuilding.

## Grouping and measurement

All records connected by project, family, declared ancestry, source string, raw hash or normalized fingerprint stay together. Rejected rows can bridge groups. A further heuristic links similar covariance and distance distributions. It can merge unrelated objects or miss variants, so inspect the groups. Each normalized fingerprint contributes one representative. Any group touching a prior inventory stays on the fitting side. Among remaining groups, the first half in a fixed SHA-256 ordering of group IDs becomes the holdout. The ordering is independent of model scores.

Creators can overlap across sides. The report lists overlapping creator IDs and a separate best-effort credit comparison that expands comma-separated teams when followed by a publisher credit. Aliases and ambiguous credit formats can evade this check. These are development results with shared sources. Use independently collected creators and object families for stronger evidence.

The aligned gallery preserves source coordinates. Three further trials independently rotate each point and view observation using uniform 3D rotations. Each modality gets its own centered, isotropically normalized frame. Depth maps are rendered again from rotated triangles, including newly visible surfaces. No filenames, physical dimensions or geometry labels enter the model. The point and view observations share a mesh and exact synthetic sensor conventions. Real scans may differ considerably.

Each direction ranks the same held-out gallery. Ties count at their worst rank. Top-one and top-five counts for rotated trials sum three repetitions of the same objects. Divide by three times the gallery size. The repetitions cannot be treated as independent designs. Top-five is trivial for galleries of five or fewer.

Compare all methods on the same observations.

- Sorted spans compare normalized axis extents of sampled points and back-projected visible pixels. This can be very strong when poses agree.
- Raw statistics compare untrained geometric descriptors using Euclidean distance.
- Standardized statistics use separate training means and scales, clipping and cosine similarity.
- The two frozen [Gen-17 models](MULTI17.md) compare point and view embeddings learned through language. Their original objective differs from direct matching.
- The fitted metric learns bounded corrections to the raw descriptors. Evaluate its benefit against raw statistics as well as the earlier networks.

## Geometry and optimization

Each observation uses 2,048 area-weighted surface points or three 64 × 64 signed front-depth images and masks. Depth pixels are back-projected. Three silhouettes and the measured front surfaces carve a voxel hull. Its boundary estimates the hidden surface. Very small reconstructions fall back to visible points. Cavities and thin features may disappear.

Both branches compute 52 statistics after centering and root-mean-square radius normalization. They include principal spreads and quantiles of radial distances, pair distances, absolute principal coordinates and two neighborhood scales. Sampling, voxelization and near-equal principal axes can still affect these statistics. The learned metric uses point positions. Normals are retained for the frozen comparison.

Each branch has a 52 → 48 → 52 network that reads clipped, training-standardized statistics. Its tanh output can adjust each raw statistic by at most 0.04. The experiment uses one original pose plus six independently rotated pairs per training object. Each update samples independent observations for the two branches and up to 48 distinct objects. AdamW runs 300 updates with symmetric contrastive cross-entropy on negative squared distances and a paired distance penalty. Seeds are fixed. Exact floating-point reproduction depends on the environment. Worker count changes preprocessing parallelism.

## Search a reviewed local gallery

```sh
python -m cadbench.learn18_search --weights runs/local-fit/model.pt \
  --query runs/query.npz --gallery runs/candidates/*.npz \
  --direction points_to_views
```

Use `views_to_points` for the reverse direction. Lower Euclidean distance ranks first. Scores are uncalibrated and every supplied candidate gets a rank. The search helper expects complete, trusted Gen-16 NPZ files and uses only the selected vector from each. It does not check permission records. In Python, `cadbench.learn18.load(path)` loads the checkpoint and `encode(model, arrays)` returns the two 52-component vectors.
