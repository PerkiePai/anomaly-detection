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


def add_noise(img, sigma=10, seed=0):
    """Add Gaussian noise (sigma in 0-255 units) to an RGB uint8 image; same seed = same noise."""
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def denoise(img, d=5, sigma_color=40, sigma_space=5):
    """Bilateral filter: smooths noise but keeps edges. RGB uint8 in, RGB uint8 out."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def preprocess(img):
    """Illumination flattening then CLAHE. RGB uint8 in, gray as 3 equal channels (uint8 RGB) out."""
    gray = (np.clip(clahe(flatten_illumination(img)), 0, 1) * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


class Preprocessed:
    """Wrap any method so it fits and scores on preprocessed images."""

    def __init__(self, method):
        self.method = method

    def fit(self, good_imgs):
        self.method.fit([preprocess(img) for img in good_imgs])
        return self

    def score(self, img):
        return self.method.score(preprocess(img))
