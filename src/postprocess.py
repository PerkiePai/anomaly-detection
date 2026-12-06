import cv2
import numpy as np


def clean_mask(
    mask: np.ndarray,
    kernel_size: int = 3,
    opening_iterations: int = 1,
    closing_iterations: int = 0,
    *,
    min_component_area: int = 20,
) -> np.ndarray:
    """Open a binary mask, optionally close gaps, then remove small components.

    Input: 2-D bool, 0/1 or 0/255 array; threshold continuous anomaly maps first.
    Output: a new array with the same shape, dtype and foreground encoding.
    kernel_size: positive odd side length of a rectangular kernel (default 3).
    opening_iterations / closing_iterations: counts; zero skips the operation.
    min_component_area: minimum 8-connected area in pixels; zero skips filtering.
    Empty and all-background masks return unchanged copies.
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if mask.dtype.kind not in "buif":
        raise TypeError("mask must have a boolean or real numeric dtype")

    for name, value in (
        ("kernel_size", kernel_size),
        ("opening_iterations", opening_iterations),
        ("closing_iterations", closing_iterations),
        ("min_component_area", min_component_area),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be positive and odd")

    foreground = mask[mask != 0]
    if not foreground.size:
        return mask.copy()
    foreground_value = foreground[0]
    if foreground_value not in (1, 255) or np.any(foreground != foreground_value):
        raise ValueError("mask must be binary with foreground uniformly 1 or 255")

    binary = (mask != 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(kernel_size), int(kernel_size)))
    if opening_iterations:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=int(opening_iterations))
    if closing_iterations:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=int(closing_iterations))
    if min_component_area:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_component_area
        keep[0] = False
        binary = keep[labels].astype(np.uint8)
    return binary.astype(mask.dtype) * foreground_value
