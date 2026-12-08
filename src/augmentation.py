"""Deterministic augmentation for normal RGB training images."""

from collections.abc import Sequence
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray


SEED = 42
COPY_FRACTION = 0.25


def _sample_indices(images):
    rng = np.random.default_rng(SEED)
    count = int(len(images) * COPY_FRACTION)
    return rng, rng.choice(len(images), size=count, replace=False)


def _to_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def brightness_copies(
    images: Sequence[NDArray[np.uint8]], *, offsets: tuple[int, ...]
) -> list[NDArray[np.uint8]]:
    """Sample images without replacement and shift all RGB channels equally."""
    rng, indices = _sample_indices(images)
    sampled_offsets = rng.choice(offsets, size=len(indices))
    return [
        np.clip(images[index].astype(np.int16) + offset, 0, 255).astype(np.uint8)
        for index, offset in zip(indices, sampled_offsets, strict=True)
    ]


def rotation_copies(images: Sequence[NDArray[np.uint8]], *, degrees: float) -> list[NDArray[np.uint8]]:
    """Rotate sampled images around their centers with balanced signed angles."""
    rng, indices = _sample_indices(images)
    angles = np.resize((-degrees, degrees), len(indices))
    rng.shuffle(angles)
    copies = []
    for index, angle in zip(indices, angles, strict=True):
        image = images[index]
        height, width = image.shape[:2]
        center = ((width - 1) / 2, (height - 1) / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        copies.append(cv2.warpAffine(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ))
    return copies


def gaussian_blur_copies(
    images: Sequence[NDArray[np.uint8]], *, sigma_range: tuple[float, float]
) -> list[NDArray[np.uint8]]:
    """Blur sampled images with a uniformly drawn Gaussian sigma per copy."""
    rng, indices = _sample_indices(images)
    sigmas = rng.uniform(*sigma_range, size=len(indices))
    return [
        cv2.GaussianBlur(images[index], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        for index, sigma in zip(indices, sigmas, strict=True)
    ]


def noise_blur_copies(
    images: Sequence[NDArray[np.uint8]], *, noise_sigma_range: tuple[float, float],
    blur_sigma_range: tuple[float, float], copies_per_blur_mode: int,
) -> list[NDArray[np.uint8]]:
    """Replace excess blur and noise-then-blur copies with noise-only copies."""
    noise_rng, indices = _sample_indices(images)
    originals = [images[index] for index in indices]
    noisy = [
        _to_uint8(image.astype(np.float64) + noise_rng.normal(
            0, noise_rng.uniform(*noise_sigma_range), size=image.shape
        ))
        for image in originals
    ]
    blur_rng, _ = _sample_indices(images)
    sigmas = blur_rng.uniform(*blur_sigma_range, size=len(indices))

    # Keep the original sampled assignments for the retained blur copies.
    assignments = np.arange(len(indices)) % 3
    np.random.default_rng([SEED, 1]).shuffle(assignments)
    for blur_mode in (1, 2):
        positions = np.flatnonzero(assignments == blur_mode)
        assignments[positions[copies_per_blur_mode:]] = 0

    copies = []
    for original, noised, sigma, mode in zip(originals, noisy, sigmas, assignments, strict=True):
        if mode == 0:
            copies.append(noised)
        else:
            image = original if mode == 1 else noised
            copies.append(cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE))
    return copies


def contrast_copies(
    images: Sequence[NDArray[np.uint8]], *, factors: tuple[float, ...]
) -> list[NDArray[np.uint8]]:
    """Scale sampled RGB images around mid-gray."""
    rng, indices = _sample_indices(images)
    gains = rng.choice(factors, size=len(indices))
    return [
        _to_uint8((images[index].astype(np.float64) - 127.5) * gain + 127.5)
        for index, gain in zip(indices, gains, strict=True)
    ]


def gamma_copies(
    images: Sequence[NDArray[np.uint8]], *, factors: tuple[float, ...]
) -> list[NDArray[np.uint8]]:
    """Apply one sampled gamma exponent to all RGB channels per copy."""
    rng, indices = _sample_indices(images)
    exponents = rng.choice(factors, size=len(indices))
    return [
        _to_uint8(255 * (images[index] / 255.0) ** exponent)
        for index, exponent in zip(indices, exponents, strict=True)
    ]


def brightness_blur_copies(
    images: Sequence[NDArray[np.uint8]], *, offsets: tuple[int, ...], sigma_range: tuple[float, float]
) -> list[NDArray[np.uint8]]:
    """Return brightness, blur, and brightness-then-blur copies of the same sample."""
    brightness = brightness_copies(images, offsets=offsets)
    # Replay the sample with a separate random stream to match the selected experiment.
    rng, indices = _sample_indices(images)
    originals = [images[index] for index in indices]
    sigmas = rng.uniform(*sigma_range, size=len(brightness))
    return brightness + [
        cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        for group in (originals, brightness)
        for image, sigma in zip(group, sigmas, strict=True)
    ]


# Step +3: extra good Train copies per category (data preparation only; the method is the same as +2).
RECIPES = {
    "grid": partial(rotation_copies, degrees=1),
    "bottle": partial(gaussian_blur_copies, sigma_range=(0.5, 0.8)),
    "carpet": partial(contrast_copies, factors=(0.90, 0.925, 0.95, 1.05, 1.075, 1.10)),
    "leather": partial(noise_blur_copies, noise_sigma_range=(2, 4), blur_sigma_range=(0.45, 0.65), copies_per_blur_mode=5),
    "tile": partial(gamma_copies, factors=(0.90, 0.95, 1.05, 1.10)),
    "transistor": partial(brightness_blur_copies, offsets=(*range(-8, -3), *range(4, 9)), sigma_range=(0.5, 0.8)),
}


def augment(category, train):
    """Train images plus the category's augmented copies."""
    return train + RECIPES[category](train)
