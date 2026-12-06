"""Bottle anomaly detection using a median template in polar coordinates."""

from collections.abc import Iterable

import cv2
import numpy as np
from numpy.typing import NDArray


class PolarTemplate:
    """Fit on good 256×256 RGB images and score defects in image coordinates."""

    def __init__(self) -> None:
        self.template: NDArray[np.float32] | None = None
        self.reference_circle: NDArray[np.float32] | None = None
        self.normal_variation: NDArray[np.float32] | None = None

    @staticmethod
    def _find_circle(image: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        # The outer rim gives a stronger and more consistent edge than the inner rings.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=128,
            param1=100, param2=30, minRadius=108, maxRadius=124,
        )
        return circles[0, 0] if circles is not None else None

    @staticmethod
    def _to_polar(image: NDArray[np.uint8], circle: NDArray[np.float32]) -> NDArray[np.float32]:
        x, y, radius = map(float, circle)
        # OpenCV stores radius along columns and angle along rows in this strip.
        return cv2.warpPolar(
            image.astype(np.float32) / 255, (128, 720), (x, y), radius + 5,
            cv2.WARP_POLAR_LINEAR | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR,
        )

    def fit(self, good_imgs: Iterable[NDArray[np.uint8]]) -> None:
        """Build the template and reference geometry from normal training images."""
        images = list(good_imgs)
        circles = [self._find_circle(image) for image in images]
        found = [circle for circle in circles if circle is not None]
        if not found:
            raise ValueError("Could not find a bottle rim in the training images.")

        reference = np.median(found, axis=0)
        strips = np.stack([
            self._to_polar(image, circle if circle is not None else reference)
            for image, circle in zip(images, circles, strict=True)
        ])
        template = np.median(strips, axis=0)
        np.subtract(strips, template, out=strips)
        np.abs(strips, out=strips)
        self.normal_variation = np.median(strips.mean(axis=3), axis=0, overwrite_input=True)
        self.template = template
        self.reference_circle = reference

    def score(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Return a continuous 256×256 map, with higher values for possible defects."""
        if self.template is None or self.reference_circle is None or self.normal_variation is None:
            raise RuntimeError("Fit the polar template before scoring images.")

        circle = self._find_circle(image)
        if circle is None or np.linalg.norm(circle - self.reference_circle) > 8:
            circle = self.reference_circle

        strip = self._to_polar(image, circle)
        residual = np.abs(strip - self.template).mean(axis=2)
        # Downweight locations where normal bottles already vary. The floor avoids amplifying tiny differences.
        residual /= self.normal_variation + 0.025
        x, y, radius = map(float, circle)
        return cv2.warpPolar(
            residual, (image.shape[1], image.shape[0]), (x, y), radius + 5,
            cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR,
        )
