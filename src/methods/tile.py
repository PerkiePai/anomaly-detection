"""Tile: local intensity/texture deviations from good Train statistics (Tier 2).

Input: 256x256 RGB or gray, uint8 or shared preprocessed float. Output: raw
continuous 256x256 float32 scores; no smoothing, thresholding or morphology.
Set flatten=False when the runner already flattens illumination. Fit and score
must use the same preprocessing. variant='baseline' preserves the original;
'robust' uses sampled Train medians/MADs, optionally over several windows.
Tile() selects a 29x29 window without illumination flattening; Method() keeps
the original 9x9 baseline with flattening. for_category() uses Tile defaults.
The defaults maximize mean(Image AUROC, Pixel AUROC) on the shared Validation
split in the 168-configuration texture comparison, before frozen Test scoring.
Explicit constructor arguments override these selected defaults.

Karimi & Asemani (2014), doi:10.1016/j.isatra.2013.11.015, reviews statistical
tile inspection and its defect-size limitations. The multi-window combination
here is our adaptation, not their algorithm. Median/MAD follows Rousseeuw &
Croux (1993), doi:10.1080/01621459.1993.10476408. Optional shared additive
Gaussian flattening is not the logarithmic Retinex of Jobson et al.
(1997), doi:10.1109/83.557356. Thresholds/morphology remain downstream.
"""
import cv2
import numpy as np

from src.preprocess import flatten_illumination, to_gray_float


class Method:
    """Learn local mean/std statistics; score both brighter and darker deviations.

    sigma: shared illumination-flattening Gaussian scale, in pixels.
    flatten: apply illumination flattening inside this method (default True).
    local_window: odd window for local intensity mean and texture std.
    eps: minimum Train feature std for stable normalization.
    variant: 'baseline' mean/std calibration or experimental 'robust' median/MAD.
    local_windows: optional odd windows, e.g. (3, 9) for cracks and texture.
        None preserves the single local_window. Scores average all features.
    """

    def __init__(self, sigma=25, flatten=True, local_window=9, eps=1e-3, *,
                 variant="baseline", local_windows=None):
        if not np.isfinite([sigma, eps]).all() or sigma <= 0 or eps <= 0:
            raise ValueError("sigma and eps must be positive and finite")
        if not isinstance(flatten, bool):
            raise ValueError("flatten must be a boolean")
        if isinstance(local_window, (bool, np.bool_)) or not isinstance(local_window, (int, np.integer)):
            raise ValueError("local_window must be a positive odd integer")
        if local_window < 1 or local_window % 2 == 0:
            raise ValueError("local_window must be a positive odd integer")
        self.sigma, self.flatten = sigma, flatten
        self.local_window, self.eps = int(local_window), eps
        if variant not in ("baseline", "robust"):
            raise ValueError("variant must be 'baseline' or 'robust'")
        windows = (local_window,) if local_windows is None else tuple(local_windows)
        if not windows or any(isinstance(w, (bool, np.bool_)) or not isinstance(w, (int, np.integer))
                              or w < 1 or w % 2 == 0 for w in windows):
            raise ValueError("local_windows must contain positive odd integers")
        if len(set(windows)) != len(windows):
            raise ValueError("local_windows must not contain duplicates")
        self.variant, self.local_windows = variant, windows
        self.feature_mean_ = self.feature_std_ = None
        self.feature_center_ = self.feature_scale_ = None

    def _features(self, img):
        if not isinstance(img, np.ndarray) or img.shape not in ((256, 256), (256, 256, 3)):
            raise ValueError("image must be a 256x256 RGB or grayscale NumPy array")
        if img.dtype != np.uint8 and img.dtype.kind != "f":
            raise ValueError("image must be uint8 or floating point")
        gray = to_gray_float(img)
        if not np.isfinite(gray).all():
            raise ValueError("image must contain only finite values")
        if self.flatten:
            magnitude = float(np.max(np.abs(gray)))
            if magnitude > np.finfo(np.float32).max / gray.size:
                # Flattening is linear. Scaling protects the shared float32
                # mean/blur from overflow without changing ordinary inputs.
                gray = flatten_illumination(gray / magnitude, sigma=self.sigma).astype(np.float64) * magnitude
            else:
                gray = flatten_illumination(gray, sigma=self.sigma)
        # Float64 moments avoid cancellation for nearly uniform surfaces.
        gray = gray.astype(np.float64)
        features = []
        for width in self.local_windows:
            window = (width, width)
            mean = cv2.blur(gray, window)
            variance = np.maximum(cv2.blur(gray ** 2, window) - mean ** 2, 0)
            features.extend((mean, np.sqrt(variance)))
        return np.stack(features, axis=-1)

    def fit(self, good_imgs):
        """Stream pooled feature means/stds from caller-selected good Train images."""
        self.feature_mean_ = self.feature_std_ = None
        self.feature_center_ = self.feature_scale_ = None
        self.training_count_ = 0
        total = np.zeros(2 * len(self.local_windows), dtype=np.float64)
        second = np.zeros_like(total)
        count = 0
        samples = []
        for img in good_imgs:
            features = self._features(img)
            total += features.mean(axis=(0, 1))
            second += np.mean(features ** 2, axis=(0, 1))
            if self.variant == "robust":
                # Sample interior pixels evenly; no random seed or full Train stack.
                margin = max(self.local_windows) // 2
                interior = features[margin:256 - margin, margin:256 - margin]
                if not interior.size:
                    raise ValueError("local_windows leave no interior feature samples")
                flat = interior.reshape(-1, features.shape[-1])
                ids = np.linspace(0, len(flat) - 1, min(len(flat), 1024), dtype=int)
                samples.append(flat[ids])
            count += 1
        if not count:
            raise ValueError("good_imgs must contain at least one good training image")
        mean = total / count
        if self.variant == "robust":
            values = np.concatenate(samples)
            self.feature_center_ = np.median(values, axis=0)
            self.feature_scale_ = np.maximum(1.4826 * np.median(np.abs(values - self.feature_center_), axis=0), self.eps)
        self.feature_mean_ = mean
        self.feature_std_ = np.sqrt(np.maximum(second / count - mean ** 2, 0))
        self.training_count_ = count
        return self

    def score(self, img) -> np.ndarray:
        """Mean absolute feature deviation in fixed Train-standard-deviation units."""
        if self.feature_mean_ is None:
            raise RuntimeError("fit(good_imgs) must succeed before score(img)")
        center = self.feature_center_ if self.variant == "robust" else self.feature_mean_
        spread = self.feature_scale_ if self.variant == "robust" else np.maximum(self.feature_std_, self.eps)
        deviation = (np.abs(self._features(img) - center) / spread).mean(axis=-1)
        return np.minimum(deviation, np.finfo(np.float32).max).astype(np.float32)


class Tile(Method):
    """Runner defaults: baseline scoring, 29x29 window, no light flattening.

    Use Method() for the original baseline. To reproduce the previous runner
    configuration, pass local_window=15, flatten=True explicitly.
    """

    def __init__(self, **params):
        # ค่าที่เลือกจาก Validation อยู่ในไฟล์นี้โดยตรง ไม่ต้องใช้ preset ภายนอก
        params.setdefault("local_window", 29)
        params.setdefault("flatten", False)
        super().__init__(**params)


def for_category(category, **params):
    """Val-selected 29x29 window without flattening, unless overridden.

    Original Tile: Method(), or local_window=9, flatten=True explicitly.
    Robust calibration and multiple windows remain experimental.
    """
    if category == "tile":
        return Tile(**params)
    raise ValueError(f"Tile is not used for {category!r}; it covers tile")
