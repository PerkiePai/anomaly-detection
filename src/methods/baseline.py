# Naive baseline: |test - mean good image|
import numpy as np
from src.preprocess import to_gray_float


class MeanDiff:
    def __init__(self):
        self.mean = None

    def fit(self, good_imgs):
        # Average the good Train images pixel by pixel
        grays = [to_gray_float(im).astype(np.float64) for im in good_imgs]
        if not grays:
            raise ValueError("MeanDiff.fit got no images")
        self.mean = np.mean(grays, axis=0).astype(np.float32)
        return self

    def score(self, img):
        g = to_gray_float(img)
        if g.shape != self.mean.shape:
            raise ValueError(f"image is {g.shape}, fit was on {self.mean.shape}")
        return np.abs(g - self.mean).astype(np.float32)
