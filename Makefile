# Every number and figure in the paper comes from one of these targets.
PY ?= python
TEX ?= latexmk -pdf
export PYTHONPATH := $(CURDIR)

.PHONY: help test fig1 pilot mnist sweep nav proposal paper clean-results

help:
	@echo "make test    unit tests (CPU, seconds)"
	@echo "make fig1    L15 Fig. 1 reproduction -> results/summary/repro_fig1.md, paper/figures/fig1_repro.pdf"
	@echo "make pilot   extension pilot (exact prior, spread 0.15 vs 0.6) -> results/summary/pilot_spread.md"
	@echo "make mnist   MNIST reproduction (TODO)"
	@echo "make sweep   extension: spread-ratio sweep on analytic priors (TODO)"
	@echo "make nav     extension: learned Diffusion Policy (TODO)"
	@echo "make proposal build paper/proposal/proposal.pdf (TEX=tectonic also works)"
	@echo "make paper   build paper/main.pdf"

test:
	$(PY) -m pytest -q

fig1:
	$(PY) scripts/run_inverse.py configs/repro_fig1.yaml
	$(PY) scripts/aggregate.py configs/repro_fig1.yaml
	$(PY) scripts/plot/fig1.py configs/repro_fig1.yaml

pilot:
	$(PY) scripts/run_inverse.py configs/pilot_spread.yaml
	$(PY) scripts/aggregate.py configs/pilot_spread.yaml

mnist:
	$(PY) scripts/train_mnist.py

sweep nav:
	@echo "TODO: '$@' is not implemented yet (see configs/)"; exit 1

proposal:
	cd paper/proposal && $(TEX) proposal.tex

paper:
	cd paper && $(TEX) main.tex

clean-results:
	rm -rf results/repro_* results/ext_* results/pilot_*
