"""Naive baseline: |test - mean good image|.

Experiment steps (project-plan.md Section 4):
    Baseline  MeanDiff()                  grayscale only
    +1        MeanDiff(preprocess=True)   illumination flattening + CLAHE first

Follows the shared interface: fit(good_imgs) then score(img) -> 256x256 float32 map,
higher = more anomalous. The map is the raw |difference| (no smoothing, no threshold);
evaluate.py smooths it for the image score and picks the threshold on Val.

On textures the mean good image is nearly flat grey (the pattern is shifted from image to
image), so the whole texture shows up as difference and this baseline is expected to score low.
"""
import numpy as np

from src.preprocess import clahe, flatten_illumination, to_gray_float


class MeanDiff:
    """Pixel-wise distance to the mean good image.

    preprocess: False = grayscale only (Baseline); True = flattening + CLAHE (+1)
    """

    def __init__(self, preprocess=False):
        self.preprocess = preprocess
        self.mean = None

    def _prep(self, img):
        if self.preprocess:
            return clahe(flatten_illumination(img))
        return to_gray_float(img)

    def fit(self, good_imgs):
        """Average the (preprocessed) good Train images pixel by pixel."""
        total, n = None, 0
        for im in good_imgs:  # running sum, so a generator such as load_split works
            g = self._prep(im)
            total = g.astype(np.float64) if total is None else total + g
            n += 1
        if n == 0:
            raise ValueError("MeanDiff.fit got no images")
        self.mean = (total / n).astype(np.float32)
        return self

    def score(self, img):
        """|image - mean good image|."""
        g = self._prep(img)
        if g.shape != self.mean.shape:
            raise ValueError(f"image is {g.shape}, fit was on {self.mean.shape}")
        return np.abs(g - self.mean).astype(np.float32)


def for_category(category, **params):
    """The baseline is the same for every category."""
    return MeanDiff(**params)
