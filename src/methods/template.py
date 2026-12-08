"""Detect Transistor defects with a phase-aligned median RGB template."""

from collections.abc import Iterable
from itertools import chain

import cv2
import numpy as np
from numpy.typing import NDArray

from src.augmentation import brightness_blur_copies, brightness_copies
from src.preprocess import to_gray_float


BRIGHTNESS_OFFSETS = (*range(-8, -3), *range(4, 9))
BLUR_SIGMA_RANGE = (0.5, 0.8)


def _alignment_signal(
    image: NDArray[np.uint8] | NDArray[np.float32], window: NDArray[np.float32]
) -> NDArray[np.float32]:
    if image.shape[:2] != window.shape:
        raise ValueError(f"Expected image size {window.shape}, got {image.shape[:2]}")
    gray = to_gray_float(image)
    return (gray - gray.mean()) * window


def _estimate_shift(
    reference: NDArray[np.float32], moving: NDArray[np.float32]
) -> tuple[float, float]:
    (dx, dy), response = cv2.phaseCorrelate(reference, moving)
    if not np.isfinite((dx, dy, response)).all() or response <= 0:
        return 0.0, 0.0
    return dx, dy


def _translation(dx: float, dy: float) -> NDArray[np.float32]:
    return np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)


class GoldenTemplate:
    """Fit on normal RGB images and score residuals in the input image frame."""

    # Selected on the Transistor validation split.
    evaluation_options = {
        "top_k": 17_751,
        "min_recall": 0.80,
        "minimize_false_positives": True,
    }

    def __init__(
        self,
        *,
        max_scoring_shift: float | None = 2.0,
        variation_floor: float | None = 0.01,
        residual_sigma: float = 4.0,
        augment_brightness: bool = True,
        augment_brightness_and_blur: bool = False,
    ) -> None:
        if max_scoring_shift is not None and not 0 <= max_scoring_shift < np.inf:
            raise ValueError("max_scoring_shift must be non-negative and finite or None")
        if variation_floor is not None and not 0 < variation_floor < np.inf:
            raise ValueError("variation_floor must be positive and finite or None")
        if not 0 <= residual_sigma < np.inf:
            raise ValueError("residual_sigma must be non-negative and finite")
        self.max_scoring_shift = max_scoring_shift
        self.variation_floor = variation_floor
        self.residual_sigma = residual_sigma
        self.augment_brightness = augment_brightness
        self.augment_brightness_and_blur = augment_brightness_and_blur
        self._template: NDArray[np.float32] | None = None
        self._reference: NDArray[np.float32] | None = None
        self._window: NDArray[np.float32] | None = None
        self._normal_variation: NDArray[np.float32] | None = None

    def fit(self, good_imgs: Iterable[NDArray[np.uint8]]) -> None:
        if self.augment_brightness or self.augment_brightness_and_blur:
            originals = list(good_imgs)
            if self.augment_brightness_and_blur:
                copies = brightness_blur_copies(originals, offsets=BRIGHTNESS_OFFSETS, sigma_range=BLUR_SIGMA_RANGE)
            else:
                copies = brightness_copies(originals, offsets=BRIGHTNESS_OFFSETS)
            good_imgs = chain(originals, copies)
        images = iter(good_imgs)
        first = next(images, None)
        if first is None:
            raise ValueError("GoldenTemplate.fit requires at least one normal image")

        height, width = first.shape[:2]
        size = (width, height)
        window = cv2.createHanningWindow(size, cv2.CV_32F)
        reference = _alignment_signal(first, window)
        aligned = [first]
        for image in images:
            dx, dy = _estimate_shift(reference, _alignment_signal(image, window))
            aligned.append(
                cv2.warpAffine(image, _translation(-dx, -dy), size, borderMode=cv2.BORDER_REPLICATE)
            )

        stack = np.stack(aligned)
        template = np.median(stack, axis=0).astype(np.float32) / 255
        variation = None
        if self.variation_floor is not None:
            differences = stack.astype(np.float32) / 255
            differences -= template
            np.abs(differences, out=differences)
            variation = np.median(differences.mean(axis=3), axis=0, overwrite_input=True)
        self._reference = _alignment_signal(template, window)
        self._window = window
        self._template = template
        self._normal_variation = variation

    def score(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        if self._template is None or self._reference is None or self._window is None:
            raise RuntimeError("Call GoldenTemplate.fit before score")

        dx, dy = _estimate_shift(self._reference, _alignment_signal(image, self._window))
        # Larger shifts can be the defect itself (the MVTec "misplaced" class).
        if self.max_scoring_shift is not None and np.hypot(dx, dy) > self.max_scoring_shift:
            dx = dy = 0.0
        height, width = self._window.shape
        transform = _translation(dx, dy)
        size = (width, height)
        # Move the template to the input frame so residual pixels match the ground-truth mask.
        expected = cv2.warpAffine(self._template, transform, size)
        covered = cv2.warpAffine(np.ones((height, width), np.float32), transform, size) == 1
        residual = np.abs(image.astype(np.float32) / 255 - expected).mean(axis=2)
        if self._normal_variation is not None and self.variation_floor is not None:
            variation = cv2.warpAffine(self._normal_variation, transform, size)
            residual /= variation + self.variation_floor
        residual[~covered] = 0
        if self.residual_sigma:
            residual = cv2.GaussianBlur(residual, (0, 0), self.residual_sigma)
            residual[~covered] = 0
        return residual
