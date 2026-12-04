export XDG_CACHE_HOME := $(CURDIR)/.cache
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
PY := .venv/bin/python
GPU_PY ?= .venv-cuda/bin/python
ifndef OUT
OUT := runs/$(shell date -u +%Y%m%dT%H%M%SZ)
endif
COUNT ?= 1000
.PHONY: setup setup-cuda doctor test smoke cad cpu-target gpu-target forecast
setup:
	scripts/setup cpu
setup-cuda:
	scripts/setup cuda
doctor:
	$(PY) -m cadbench.host
test:
	$(PY) -m unittest discover -v
smoke:
	$(PY) -m cadbench.bench --count 15 --output "$(OUT)/cad"
	$(PY) -m cadbench.train --preset smoke --tokens 8192 --output "$(OUT)/train"
cad:
	$(PY) -m cadbench.bench --count $(COUNT) --output "$(OUT)/cad"
cpu-target:
	$(PY) -m cadbench.train --preset target --device cpu --context 2048 --threads 5 --batch-size 1 --accumulation 1 --tokens 8192 --output "$(OUT)/cpu-target"
gpu-target:
	$(GPU_PY) -m cadbench.train --preset target --device cuda --context 2048 --batch-size 4 --accumulation 16 --warmup 2 --tokens 10000000 --output "$(OUT)/gpu-target"
forecast:
	$(PY) -m cadbench.forecast --cad "$(OUT)/cad/summary.json" $(if $(GPU),--gpu "$(GPU)",)

.PHONY: runpod-package runpod-rehearsal
runpod-package:
	$(PY) scripts/build-runpod.py ../cad4090.zip
runpod-rehearsal:
	$(PY) -m cadbench.runpod --cpu-rehearsal --output "$(OUT)/rehearsal"

.PHONY: phase1-demo phase1-pilot
JOBS ?= 2
phase1-demo:
	$(PY) -m cadbench.phase1 examples/phase1/demo.jsonl --output "$(OUT)" --jobs "$(JOBS)"
phase1-pilot:
	$(PY) -m cadbench.pilot --output "$(OUT)" --count 100 --jobs "$(JOBS)"

.PHONY: partdesign-demo partdesign-pilot
partdesign-demo:
	$(PY) -m cadbench.phase1 examples/partdesign/demo.jsonl --output "$(OUT)" --timeout 240
partdesign-pilot:
	$(PY) -m cadbench.pilot --partdesign --output "$(OUT)" --count 100 --jobs "$(JOBS)"
	$(PY) -m cadbench.roundtrip "$(OUT)" --output "$(OUT)/roundtrip.json"

.PHONY: feature-pilot
feature-pilot:
	$(PY) -m cadbench.feature_pilot --output "$(OUT)" --jobs "$(JOBS)"

.PHONY: sketch-benchmark
sketch-benchmark:
	$(PY) -m cadbench.compare_coverage --freecad "$(FC)" --cadquery "$(CQ)" --output "$(OUT)" --jobs "$(JOBS)"
	$(PY) -m cadbench.roundtrip "$(OUT)" --output "$(OUT)/roundtrip.json" --jobs "$(JOBS)"
	$(PY) -m cadbench.qualify_sketches "$(OUT)"

.PHONY: milestone-benchmark
milestone-benchmark:
	$(MAKE) sketch-benchmark OUT="$(OUT)/single" FC="$(FC)" CQ="$(CQ)" JOBS="$(JOBS)" PY="$(PY)"
	$(PY) -m cadbench.scene_benchmark --freecad "$(FC)" --cadquery "$(CQ)" --output "$(OUT)/scenes"
	$(PY) -m cadbench.milestones --single "$(OUT)/single" --scenes "$(OUT)/scenes" --output "$(OUT)/combined.json"

.PHONY: pilot-synthetic pilot-train pilot-report
pilot-synthetic:
	$(PY) -m cadbench.synthetic_parts --output "$(OUT)" --jobs "$(JOBS)"
	$(PY) scripts/check-synthetic.py "$(OUT)"
pilot-train:
	$(PY) -m cadbench.tiny_cad train results/phase1-pilot/synthetic-pairs.jsonl "$(OUT)"
pilot-report:
	$(PY) scripts/pilot-report.py --dashboard "$(OUT).html"

.PHONY: hybrid-data hybrid-train hybrid-native hybrid-evaluate hybrid-demo
hybrid-data:
	$(PY) -m cadbench.hybrid_data --output runs/hybrid-data --jobs $(JOBS)
	$(PY) scripts/hybrid-challenge.py runs/hybrid-challenge
	$(PY) -m cadbench.hybrid_eval assemble
hybrid-train:
	$(PY) -m cadbench.hybrid_eval train --jobs $(JOBS)
hybrid-native:
	$(PY) -m cadbench.hybrid_native runs/hybrid-data/checked.jsonl --refs runs/hybrid-data/refs --output runs/hybrid-native --jobs $(JOBS)
	$(PY) -m cadbench.hybrid_native runs/hybrid-challenge/checked.jsonl --refs runs/hybrid-challenge/refs --output runs/challenge-native --jobs $(JOBS)
hybrid-evaluate:
	$(PY) -m cadbench.hybrid_eval evaluate --jobs $(JOBS)
hybrid-demo:
	$(PY) -m cadbench.hybrid --checkpoint "$(CHECKPOINT)" --output "$(OUT)" --edit 'Set @3 to 6 mm' 'Make a plate of width 100.6 mm, depth 80.5 mm, thickness 2.18 cm. Add a centered round boss of diameter 0.18 in and height 0.31 cm. Add round posts with the same diameter as the center feature and height 5.3 mm at plus and minus a quarter of the depth on the Y axis. Drill through holes at all four combinations of quarter width and quarter depth offsets with the same diameter as the axis pair.'
CHECKPOINT ?= weights/hybrid.pt

.PHONY: language-data language-train language-references language-evaluate language-report
language-data:
	$(PY) -m cadbench.language prepare
language-train:
	$(PY) -m cadbench.language train
	$(PY) -m cadbench.language calibrate
language-references:
	$(PY) -m cadbench.language_eval references --jobs $(JOBS)
language-evaluate:
	$(PY) -m cadbench.language_eval evaluate --jobs $(JOBS)
language-report:
	$(PY) scripts/language-report.py "$(OUT).html"
