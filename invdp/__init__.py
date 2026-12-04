"""Training-free posterior sampling (DPS, PiGDM, range-null-space projection).

The same method code runs on analytic priors (exact Tweedie estimate) and on learned
networks (MNIST denoiser, Diffusion Policy), so approximation error and learning error
can be measured separately.
"""
