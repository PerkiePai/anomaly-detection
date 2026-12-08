"""Wood reconstruction and Leather energy deviations.

Good Train images determine the dominant grain band at each scale. Suppress
those bands and the approximation, then reconstruct the off-grain residual.
Leather instead measures local energy deviations across all detail bands.
Input: 256x256 RGB or gray, uint8 or preprocessed float. Output: continuous
256x256 float32 scores. Smoothing, thresholds and morphology stay downstream.
Wavelet(category='wood') selects sym4/level-5 with scale weights;
Wavelet(category='leather') selects Haar/level-4, a 3x3 energy window and scale
weights. Method() preserves the original Haar/level-2 baseline.
Defaults maximize mean(Image AUROC, Pixel AUROC) on the shared Validation split
in the 168-configuration texture comparison, before frozen Test scoring.
for_category() uses the selected defaults without an external preset file.
variant='baseline' preserves the original scoring rule. 'robust' is an
experimental adaptation: log-energy median/MAD calibration and soft, locally
adaptive grain suppression. It is not a reproduction of a published algorithm.

References: Tsai & Hsiao (2001), doi:10.1016/S0031-3203(00)00071-6
(selective reconstruction); Vaideliene & Valantinas (2016), doi:10.5566/ias.1561
(normal-only wavelet statistics); Sobral (2005), doi:10.1007/11492542_83,
Section 3.2 (energy-filter background; his proposed method uses signed responses
and labelled defects); Rousseeuw & Croux (1993), doi:10.1080/01621459.1993.10476408
(MAD scale, not evidence of performance on MVTec).
Navarro et al. (2016), doi:10.3390/s16081178, discusses decomposition/selection
trade-offs; our fixed Val-selected depth does not implement their entropy rule.
"""
import cv2
import numpy as np
import pywt

from src.preprocess import to_gray_float


class Method:
    """Wood reconstructs off-grain details; Leather compares all local energies.

    wavelet / level: DWT basis and depth (Haar, 2 initially).
    energy_window: odd local energy window in subband pixels.
    dominance_ratio: strongest band must exceed the next by this factor.
    eps: minimum energy scale, including for constant normal images.
    variant: original 'baseline' or experimental 'robust'.
    grain_consistency: fraction of Train images agreeing on a dominant band.
    grain_weight: minimum retained grain amplitude in the robust variant.
    grain_z: robust log-energy deviation at which grain suppression relaxes.
    robust_floor: minimum log-energy MAD scale (dimensionless).
    padding: optional reflective image margin, a multiple of 2**level.
    scale_weights: reconstruction/energy weights, coarsest to finest.
    """

    def __init__(self, category="wood", wavelet="haar", level=2,
                 energy_window=5, dominance_ratio=2.0, eps=1e-6, *,
                 variant="baseline", grain_consistency=0.75, grain_weight=0.05,
                 grain_z=3.0, robust_floor=0.1, padding=0, scale_weights=None):
        if category not in ("wood", "leather"):
            raise ValueError("category must be 'wood' or 'leather'")
        self.category, self.wavelet = category, pywt.Wavelet(wavelet)
        if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)):
            raise ValueError("level must be a positive integer")
        if not 1 <= level <= pywt.dwt_max_level(256, self.wavelet.dec_len):
            raise ValueError("level is outside the supported range for 256x256 images")
        if isinstance(energy_window, (bool, np.bool_)) or not isinstance(energy_window, (int, np.integer)):
            raise ValueError("energy_window must be a positive odd integer")
        if energy_window < 1 or energy_window % 2 == 0:
            raise ValueError("energy_window must be a positive odd integer")
        if not np.isfinite([dominance_ratio, eps]).all() or dominance_ratio <= 1 or eps <= 0:
            raise ValueError("dominance_ratio must exceed 1 and eps must be positive, both finite")
        self.level, self.energy_window = int(level), int(energy_window)
        self.dominance_ratio, self.eps = dominance_ratio, eps
        if variant not in ("baseline", "robust"):
            raise ValueError("variant must be 'baseline' or 'robust'")
        if (not np.isfinite([grain_consistency, grain_weight, grain_z, robust_floor]).all()
                or not 0 < grain_consistency <= 1 or not 0 <= grain_weight <= 1
                or grain_z < 0 or robust_floor <= 0):
            raise ValueError("invalid grain consistency, weight, deviation or robust floor")
        if (isinstance(padding, (bool, np.bool_)) or not isinstance(padding, (int, np.integer))
                or not 0 <= padding <= 256 or padding % (2 ** level)):
            raise ValueError("padding must be a multiple of 2**level between 0 and 256")
        weights = np.ones(level) if scale_weights is None else np.asarray(scale_weights, dtype=float)
        if (weights.shape != (level,) or not np.isfinite(weights).all()
                or (weights < 0).any() or weights.sum() <= 0):
            raise ValueError("scale_weights must contain level non-negative finite weights with positive sum")
        self.variant, self.padding, self.scale_weights = variant, int(padding), weights.copy()
        self.grain_consistency, self.grain_weight = grain_consistency, grain_weight
        self.grain_z, self.robust_floor = grain_z, robust_floor
        self.energy_mean_ = self.energy_std_ = self.grain_bands_ = None
        self.energy_center_ = self.energy_scale_ = self.band_weights_ = None

    def _decompose(self, img):
        if not isinstance(img, np.ndarray) or img.shape not in ((256, 256), (256, 256, 3)):
            raise ValueError("image must be a 256x256 RGB or grayscale NumPy array")
        if img.dtype != np.uint8 and img.dtype.kind != "f":
            raise ValueError("image must be uint8 or floating point")
        gray = to_gray_float(img)
        if not np.isfinite(gray).all():
            raise ValueError("image must contain only finite values")
        if self.padding:
            gray = np.pad(gray, self.padding, mode="reflect")
        # Preserve baseline arithmetic for ordinary inputs; avoid DWT overflow
        # for finite but unusually large float32 inputs.
        if np.max(np.abs(gray)) > np.finfo(np.float32).max / (4 * 2 ** self.level):
            gray = gray.astype(np.float64)
        return pywt.wavedec2(gray, self.wavelet, mode="symmetric", level=self.level)

    def _energy(self, detail):
        return cv2.blur(detail.astype(np.float64) ** 2, (self.energy_window, self.energy_window))

    def _crop(self, result):
        p = self.padding
        # Saturate only at the representable float32 limit, never per image.
        return np.minimum(result[p:p + 256, p:p + 256], np.finfo(np.float32).max).astype(np.float32)

    def fit(self, good_imgs):
        """Stream normal local energy statistics; caller supplies good Train only."""
        self.energy_mean_ = self.energy_std_ = self.grain_bands_ = None
        self.energy_center_ = self.energy_scale_ = self.band_weights_ = None
        self.training_count_ = 0
        total = np.zeros((self.level, 3), dtype=np.float64)
        second = np.zeros_like(total)
        votes = np.zeros_like(total)
        count = 0
        samples, image_means = [], []
        for img in good_imgs:
            means = np.empty_like(total)
            sampled = []
            for scale, details in enumerate(self._decompose(img)[1:]):
                for band, detail in enumerate(details):
                    energy = self._energy(detail)
                    means[scale, band] = energy.mean()
                    second[scale, band] += np.mean(energy ** 2)
                    if self.variant == "robust":
                        # Exclude filter/energy support touching the extension.
                        margin = self.wavelet.dec_len + self.energy_window // 2
                        interior = energy[margin:-margin, margin:-margin]
                        if not interior.size:
                            raise ValueError("level/window leaves no interior energy samples")
                        # Bounded, deterministic stratified samples: <=1024/band/image.
                        ids = np.linspace(0, interior.size - 1, min(interior.size, 1024), dtype=int)
                        sampled.append(np.log1p(interior.ravel()[ids] / self.eps))
                votes[scale, np.argmax(means[scale])] += 1
            total += means
            if self.variant == "robust":
                samples.append(sampled)
                image_means.append(means)
            count += 1
        if not count:
            raise ValueError("good_imgs must contain at least one good training image")

        mean = total / count
        selection = np.median(image_means, axis=0) if self.variant == "robust" else mean
        grain = []
        weights = np.ones_like(mean)
        for scale, energies in enumerate(selection):
            order = np.argsort(energies)
            strongest = order[-1]
            directional = energies[strongest] > self.dominance_ratio * max(energies[order[-2]], self.eps)
            consistent = votes[scale, strongest] / count >= self.grain_consistency
            grain.append(("h", "v", "d")[strongest] if directional and consistent else None)
            if directional and consistent and self.category == "wood":
                # Weakly directional textures retain more grain than strong ones.
                ratio = energies[order[-2]] / max(energies[strongest], self.eps)
                weights[scale, strongest] = self.grain_weight + (1 - self.grain_weight) * ratio
        if self.variant == "robust":
            centers, spreads = [], []
            for feature in range(3 * self.level):
                values = np.concatenate([sample[feature] for sample in samples])
                center = np.median(values)
                centers.append(center)
                spreads.append(max(1.4826 * np.median(np.abs(values - center)), self.robust_floor))
            self.energy_center_ = np.array(centers).reshape(self.level, 3)
            self.energy_scale_ = np.array(spreads).reshape(self.level, 3)
        self.band_weights_ = weights
        self.energy_mean_ = mean
        self.energy_std_ = np.sqrt(np.maximum(second / count - mean ** 2, 0))
        # Leather retains every detail band, even if training happens to be directional.
        self.grain_bands_ = tuple(grain) if self.category == "wood" else (None,) * self.level
        self.training_count_ = count
        return self

    def score(self, img) -> np.ndarray:
        """Return raw reconstruction magnitude (Wood) or energy deviation (Leather)."""
        if self.energy_mean_ is None:
            raise RuntimeError("fit(good_imgs) must succeed before score(img)")
        coeffs = self._decompose(img)
        if self.category == "leather":
            size = 256 + 2 * self.padding
            result = np.zeros((size, size), dtype=np.float64)
            for scale, details in enumerate(coeffs[1:]):
                for band, detail in enumerate(details):
                    energy = self._energy(detail)
                    if self.variant == "robust":
                        deviation = np.abs(np.log1p(energy / self.eps) - self.energy_center_[scale, band])
                        deviation /= self.energy_scale_[scale, band]
                    else:
                        spread = max(self.energy_std_[scale, band], self.eps)
                        deviation = np.abs(energy - self.energy_mean_[scale, band]) / spread
                    result += self.scale_weights[scale] * cv2.resize(deviation, (size, size), interpolation=cv2.INTER_LINEAR)
            return self._crop(result / (3 * self.scale_weights.sum()))

        residual = [np.zeros_like(coeffs[0])]
        for scale, (grain, details) in enumerate(zip(self.grain_bands_, coeffs[1:])):
            kept = []
            for band, (name, detail) in enumerate(zip(("h", "v", "d"), details)):
                weight = 1.0
                if name == grain:
                    weight = 0.0
                    if self.variant == "robust":
                        z = (np.log1p(self._energy(detail) / self.eps) - self.energy_center_[scale, band])
                        excess = np.maximum(z / self.energy_scale_[scale, band] - self.grain_z, 0)
                        base = self.band_weights_[scale, band]
                        weight = base + (1 - base) * excess / (1 + excess)
                if self.variant == "baseline":
                    kept_detail = np.zeros_like(detail) if name == grain else detail
                else:
                    kept_detail = detail * weight
                if self.scale_weights[scale] != 1:
                    kept_detail = kept_detail * self.scale_weights[scale]
                kept.append(kept_detail)
            residual.append(tuple(kept))
        rec = pywt.waverec2(residual, self.wavelet, mode="symmetric")
        return self._crop(np.abs(rec))


class Wavelet(Method):
    """Runner defaults selected separately for Wood and Leather on Validation.

    Explicit parameters take priority. The selected scale weights apply only
    to their selected basis/depth; a different basis/depth defaults to uniform
    weights. Pass scale_weights=None to request uniform weights explicitly.
    Method() retains the original Haar/level-2 baseline. Robust experiments
    may require a shallower depth to leave interior calibration samples.
    """

    def __init__(self, category="wood", **params):
        # น้ำหนักเรียงจากระดับหยาบไปละเอียด ตรงกับลำดับ wavedec2()[1:]
        defaults = {
            "wood": {
                "wavelet": "sym4", "level": 5, "energy_window": 5,
                "scale_weights": (0.5, 0.625, 0.75, 0.875, 1.0),
            },
            "leather": {
                "wavelet": "haar", "level": 4, "energy_window": 3,
                "scale_weights": (1.0, 0.8333333333333334, 0.6666666666666667, 0.5),
            },
        }.get(category)
        if defaults is not None:
            for name in ("wavelet", "level", "energy_window"):
                params.setdefault(name, defaults[name])
            # เปลี่ยน basis/depth แล้วไม่ติดน้ำหนักเดิมที่อาจมีจำนวนระดับไม่ตรงกัน
            if (params["wavelet"] == defaults["wavelet"]
                    and params["level"] == defaults["level"]):
                params.setdefault("scale_weights", defaults["scale_weights"])
        super().__init__(category=category, **params)


def for_category(category, **params):
    """Validation-selected defaults for Wood/Leather; explicit arguments win.

    Original rule: Method(category=category), or explicitly pass wavelet='haar',
    level=2, energy_window=5, scale_weights=None.
    Robust variants remain experimental; the selected rule is hard suppression.
    """
    if category in ("wood", "leather"):
        return Wavelet(category=category, **params)
    raise ValueError(f"Wavelet is not used for {category!r}; it covers wood, leather")
