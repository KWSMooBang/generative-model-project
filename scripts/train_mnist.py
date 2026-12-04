#!/usr/bin/env python
"""Train the MNIST denoiser on the L15 flow path (reproduction stage, 12/3-12/9).

Plan:
- data: torchvision MNIST in data/, scaled to [-1, 1]
- model: invdp.nets.unet_mnist.SmallUNet, prediction="x0"
- loss: ||x_hat(t x + (1-t) eps, t) - x||^2 with t ~ U(0, 1)
- save: checkpoints/mnist_unet.pt (about one GPU-hour on an RTX 4090)
"""
raise SystemExit("TODO: MNIST training is not implemented yet (reproduction stage, 12/3-12/9)")
