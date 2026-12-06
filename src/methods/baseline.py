# Naive baseline: |test - mean good image|
# Preprocess = False -> grayscale only, True -> illumination flattening + CLAHE
import numpy as np
from src.preprocess import clahe, flatten_illumination, to_gray_float

class MeanDiff:
    def __init__(self, preprocess=False):
        self.preprocess = preprocess
        self.mean = None
    def _prep(self, img): # use function in src.preprocess
        return clahe(flatten_illumination(img)) if self.preprocess else to_gray_float(img)
    def fit(self, good_imgs):
        # Average the (preprocessed) good Train images pixel by pixel
        total, n = 0.0, len(list(good_imgs))
        if n == 0: 
            raise ValueError("MeanDiff.fit got no images")
        for im in good_imgs: 
            total = total + self._prep(im).astype(np.float64)
        self.mean = (total / n).astype(np.float32)
        return self
    def score(self, img):
        # |image - mean good image|.
        g = self._prep(img)
        if g.shape != self.mean.shape:
            raise ValueError(f"image is {g.shape}, fit was on {self.mean.shape}")
        return np.abs(g - self.mean).astype(np.float32)

def for_category(category, **params):
    """The baseline is the same for every category."""
    return MeanDiff(**params)
