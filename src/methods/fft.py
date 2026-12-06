"""FFT methods for periodic textures, after Tsai & Hsieh 1999.

A periodic pattern puts its energy into a few sharp spectrum peaks. Zero those peaks, inverse FFT,
and what remains is the non-periodic part of the image: the defect.

    FFTNotch  2-D notch filter for Grid and Carpet
    FFT1D     1-D notch filter along the teeth for Zipper

Both follow the shared interface: fit(good_imgs) then score(img) -> 256x256 float32 map,
higher = more anomalous. The map is the raw |residual| (no smoothing, no threshold);
evaluate.py smooths it for the image score and picks the threshold on Val.
"""
import warnings

import cv2
import numpy as np

from src.preprocess import to_gray_float


def _disk(radius):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2 <= radius**2).astype(np.uint8)


def _residual(rec):
    """|reconstruction - its median|: removes the DC offset so a defect-free pixel scores ~0."""
    return np.abs(rec - np.median(rec)).astype(np.float32)


class FFTNotch:
    """2-D FFT notch filter (Grid, Carpet).

    k:         peak = mean magnitude > k * median magnitude
    radius:    notch radius around each peak, in frequency bins
    dc_radius: bins this close to DC are never notched (they hold brightness, not the pattern)
    """

    def __init__(self, k=10.0, radius=3, dc_radius=3):
        self.k, self.radius, self.dc_radius = k, radius, dc_radius
        self.peaks = self.notch = None

    def fit(self, good_imgs):
        """Find the pattern's peaks in the mean magnitude spectrum of good Train images."""
        mags = [np.abs(np.fft.fftshift(np.fft.fft2(to_gray_float(im)))) for im in good_imgs]
        mean_mag = np.mean(mags, axis=0)

        h, w = mean_mag.shape
        yy, xx = np.mgrid[0:h, 0:w]
        near_dc = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= self.dc_radius**2

        self.peaks = (mean_mag > self.k * np.median(mean_mag)) & ~near_dc
        self.notch = cv2.dilate(self.peaks.astype(np.uint8), _disk(self.radius)).astype(bool) & ~near_dc
        if not self.peaks.any():
            warnings.warn(f"FFTNotch: no peaks above k={self.k} x median; lower k or check the texture is periodic")
        return self

    def score(self, img):
        """Zero the notch bins, inverse FFT, return |residual|."""
        g = to_gray_float(img)
        if g.shape != self.notch.shape:
            raise ValueError(f"image is {g.shape}, fit was on {self.notch.shape}")
        f = np.fft.fftshift(np.fft.fft2(g))
        f[self.notch] = 0
        return _residual(np.fft.ifft2(np.fft.ifftshift(f)).real)


class FFT1D:
    """1-D FFT notch filter along one axis (Zipper: teeth repeat top to bottom, axis=0).

    Each column (axis=0) is transformed on its own; the teeth frequency is found in the
    spectrum averaged over all columns of all good Train images. Parameters as in FFTNotch.
    """

    def __init__(self, k=10.0, radius=3, dc_radius=3, axis=0):
        self.k, self.radius, self.dc_radius, self.axis = k, radius, dc_radius, axis
        self.peaks = self.notch = None
        self._shape = None

    def fit(self, good_imgs):
        grays = [to_gray_float(im) for im in good_imgs]
        self._shape = grays[0].shape
        other = 1 - self.axis
        profile = np.mean([np.abs(np.fft.fft(g, axis=self.axis)).mean(axis=other) for g in grays], axis=0)

        n = profile.size
        dist = np.abs(np.fft.fftfreq(n) * n)  # distance of each bin from DC, in bins
        self.peaks = (profile > self.k * np.median(profile)) & (dist > self.dc_radius)

        # grow each peak by +-radius bins (circularly) into the notch
        idx = np.arange(n)
        self.notch = np.zeros(n, bool)
        for p in np.flatnonzero(self.peaks):
            d = np.abs(idx - p)
            self.notch |= np.minimum(d, n - d) <= self.radius
        self.notch &= dist > self.dc_radius
        if not self.peaks.any():
            warnings.warn(f"FFT1D: no peaks above k={self.k} x median; lower k or check the axis")
        return self

    def score(self, img):
        g = to_gray_float(img)
        if g.shape != self._shape:
            raise ValueError(f"image is {g.shape}, fit was on {self._shape}")
        f = np.fft.fft(g, axis=self.axis)
        if self.axis == 0:
            f[self.notch, :] = 0
        else:
            f[:, self.notch] = 0
        return _residual(np.fft.ifft(f, axis=self.axis).real)


def for_category(category, **params):
    """The FFT method for a category, with the plan's starting values unless overridden."""
    if category in ("grid", "carpet"):
        return FFTNotch(**params)
    if category == "zipper":
        return FFT1D(**params)
    raise ValueError(f"FFT is not used for {category!r}; it covers grid, carpet, zipper")
