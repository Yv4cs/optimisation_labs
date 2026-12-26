PYTHON ?= python
EXP ?= configs/experiments/t4_qwen3b_fp16.yaml
RPS ?= 100

.PHONY: help setup setup-dev freeze env test smoke bench accuracy gate profiles figures plan

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## GPU box (Kaggle/RunPod): runtime deps + this package
	$(PYTHON) -m pip install -r requirements-kaggle.txt
	$(PYTHON) -m pip install -e .

setup-dev:  ## laptop without GPU: package + tests only
	$(PYTHON) -m pip install -e ".[dev]"

freeze:  ## record exact installed versions for this environment
	mkdir -p env
	$(PYTHON) -m pip freeze --exclude-editable > env/lock-kaggle.txt

env:  ## print GPU, driver, CUDA and runtime versions
	$(PYTHON) -m infer_lab.env_info

test:  ## unit tests (no GPU needed)
	$(PYTHON) -m pytest -q

smoke:  ## first level only, 1 repeat, 8 requests; logs to results/smoke/
	$(PYTHON) -m infer_lab.runner --exp $(EXP) --smoke

bench:  ## full sweep for EXP; appends to results/runs.jsonl
	$(PYTHON) -m infer_lab.runner --exp $(EXP)

accuracy:  ## GSM8K on EXP's server via lm-eval -> results/accuracy.jsonl (LIMIT=16: quick check -> results/smoke/)
	$(PYTHON) -m infer_lab.accuracy --exp $(EXP) $(if $(LIMIT),--limit $(LIMIT))

gate:  ## each experiment's GSM8K score against its reference (99% rule, McNemar test)
	$(PYTHON) -m infer_lab.accuracy --report

profiles:  ## power profile of every run in results/raw -> results/profiles.jsonl (no GPU needed)
	$(PYTHON) -m infer_lab.profile

plan:  ## GPUs, kW, tokens/kWh and USD per 1M tokens for RPS requests/s (more options: ARGS="--gpu H100 ...")
	$(PYTHON) -m infer_lab.plan --rps $(RPS) $(ARGS)

figures:  ## charts for docs/findings.md from results/ -> docs/img/ (run after profiles)
	$(PYTHON) -m infer_lab.figures
