# Every number and figure in the paper comes from one of these targets.
PY ?= python
GPU ?= 0
RUN = CUDA_VISIBLE_DEVICES=$(GPU) $(PY)
TEX ?= latexmk -pdf
export PYTHONPATH := $(CURDIR)

.PHONY: help test fig1 pilot mnist sweep nav nav-unicycle proposal paper clean-results

help:
	@echo "make test    unit tests (CPU, seconds)"
	@echo "make fig1    L15 Fig. 1 reproduction -> results/summary/repro_fig1.md, paper/figures/fig1_repro.pdf"
	@echo "make pilot   extension pilot (exact prior, spread 0.15 vs 0.6) -> results/summary/pilot_spread.md"
	@echo "make mnist   MNIST reproduction: classifier + denoiser training, samplers on inpainting/denoising (GPU=<index>)"
	@echo "make sweep   goal-selection bias vs spread ratio, exact prior score (CPU)"
	@echo "make nav     extension: demos, 5 Diffusion Policies, guided sampling + sweeps (GPU=<index>)"
	@echo "make nav-unicycle  the same with nonlinear unicycle dynamics (GPU=<index>)"
	@echo "make proposal build paper/proposal/proposal.pdf (TEX=tectonic also works)"
	@echo "make paper   tables + figures from results, then paper/main.pdf (TEX=tectonic also works)"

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
	$(RUN) scripts/train_mnist_classifier.py
	$(RUN) scripts/train_mnist.py configs/train_mnist.yaml
	$(RUN) scripts/run_mnist.py configs/repro_mnist.yaml

nav:
	$(PY) scripts/make_nav_demos.py configs/nav_task.yaml
	$(RUN) scripts/train_nav_policy.py configs/train_nav.yaml
	$(RUN) scripts/run_nav.py configs/ext_nav.yaml

sweep:
	$(PY) scripts/run_spread_sweep.py configs/ext_spread_sweep.yaml

nav-unicycle:
	$(PY) scripts/make_nav_demos.py configs/nav_task_unicycle.yaml
	$(RUN) scripts/train_nav_policy.py configs/train_nav_unicycle.yaml
	$(RUN) scripts/run_nav.py configs/ext_nav_unicycle.yaml

proposal:
	cd paper/proposal && $(TEX) proposal.tex

paper:
	$(PY) scripts/analysis/reference_diversity.py configs/ext_nav.yaml configs/ext_nav_unicycle.yaml
	$(PY) scripts/plot/paper_tables.py
	$(PY) scripts/plot/paper_figures.py
	cd paper && $(TEX) main.tex

clean-results:
	rm -rf results/repro_* results/ext_* results/pilot_* results/train_* results/nav_*
