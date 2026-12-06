import cv2
import numpy as np


def flatten_illumination(img, sigma=25):
    """Remove uneven lighting: image minus a large Gaussian blur (the mean is added back)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return img - blur + img.mean()


def clahe(img, clip_limit=2.0, tiles=8):
    """Boost faint, low-contrast defects with CLAHE."""
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(img8)
    return out.astype(np.float32) / 255
