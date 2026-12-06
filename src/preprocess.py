import cv2
import numpy as np


def to_gray_float(img):
    """Convert any input (uint8 or float, gray or RGB) to a float32 grayscale image in [0, 1]."""
    if img.ndim == 3:
        if img.dtype != np.uint8:
            img = img.astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255
    return img.astype(np.float32)


def flatten_illumination(img, sigma=25):
    """Remove uneven lighting: image minus a large Gaussian blur (the mean is added back).

    Input: uint8 or float, gray or RGB. Output: float32 grayscale (values may fall slightly outside [0, 1]).
    """
    img = to_gray_float(img)
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return img - blur + img.mean()


def clahe(img, clip_limit=2.0, tiles=8):
    """Boost faint, low-contrast defects with CLAHE.

    Input: uint8 or float, gray or RGB. Output: float32 grayscale in [0, 1].
    """
    img = to_gray_float(img)
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(img8)
    return out.astype(np.float32) / 255


def clahe_color(img, clip_limit=2.0, tiles=8):
    """CLAHE on the lightness channel only, so colours are kept (for PatchCore, golden template).

    Input: RGB uint8. Output: RGB uint8.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
