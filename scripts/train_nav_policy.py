#!/usr/bin/env python
"""Train the Diffusion Policy (1D temporal CNN) on data/nav/demos.pt (extension stage, 12/10-12/15).

Plan:
- model: invdp.nets.temporal_cnn.TemporalCNN conditioned on the observation o
- loss: flow-path x_hat regression, same as MNIST
- 5 training seeds -> checkpoints/nav_policy_seed{k}.pt
- evaluation wraps each checkpoint in invdp.priors.LearnedPrior(model, dim=32, cond=o)
"""
raise SystemExit("TODO: Diffusion Policy training is not implemented yet (extension stage)")
