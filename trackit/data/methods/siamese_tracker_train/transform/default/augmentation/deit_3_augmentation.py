# modified from https://github.com/facebookresearch/deit/blob/main/augment.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# The three DeiT III augmentations (gray scale, solarization, gaussian blur) applied directly to the float
# (C, H, W) tensors in [0, 1] of the pipeline. The original went through PIL (tensor -> uint8 PIL image -> op ->
# tensor), which cost a few milliseconds per crop and quantised the image to 8 bits on the way; the tensor ops
# give the same result up to that quantisation, except for the blur: PIL approximates the gaussian with box
# blurs, torchvision uses the true kernel.
import math
import numpy as np
from typing import Sequence

import torch
import torchvision.transforms.functional as F

from .pipeline import ImageOnlyAugmentation


class GaussianBlur(object):
    """Gaussian blur with a radius (sigma) drawn uniformly from [radius_min, radius_max], like PIL's GaussianBlur."""

    def __init__(self, p=0.1, radius_min=0.1, radius_max=2.):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, images: Sequence[torch.Tensor], rng_engine: np.random.Generator):
        if self.prob == 1 or (self.prob > 0 and rng_engine.random() <= self.prob):
            sigma = float(rng_engine.uniform(self.radius_min, self.radius_max))
            kernel_size = 2 * int(math.ceil(3 * sigma)) + 1  # covers +-3 sigma, odd as torchvision requires
            images = tuple(F.gaussian_blur(img, [kernel_size, kernel_size], [sigma, sigma]) for img in images)
        return images


class Solarization(object):
    """Inverts the pixels above half intensity (PIL's ImageOps.solarize with its default threshold of 128)."""

    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, images: Sequence[torch.Tensor], rng_engine: np.random.Generator):
        if self.p == 1 or (self.p > 0 and rng_engine.random() <= self.p):
            images = tuple(F.solarize(img, 0.5) for img in images)
        return images


class gray_scale(object):
    """Gray scale replicated to three channels (torchvision's Grayscale(3))."""

    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, images: Sequence[torch.Tensor], rng_engine: np.random.Generator):
        if self.p == 1 or (self.p > 0 and rng_engine.random() <= self.p):
            images = tuple(F.rgb_to_grayscale(img, num_output_channels=3) for img in images)
        return images


class DeiT3Augmentation(ImageOnlyAugmentation):
    """One of {gray scale, solarization, gaussian blur}, chosen uniformly (the DeiT III "3-Augment")."""

    def __init__(self):
        self.augmentations = ([gray_scale(p=1.0), Solarization(p=1.0), GaussianBlur(p=1.0)])

    def __call__(self, images: Sequence[torch.Tensor], rng_engine: np.random.Generator) -> Sequence[torch.Tensor]:
        aug_index = rng_engine.choice(3)
        aug = self.augmentations[aug_index]
        images = aug(images, rng_engine)
        return tuple(img.contiguous() for img in images)
