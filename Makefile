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
