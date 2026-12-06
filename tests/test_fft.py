"""Synthetic checks for src/methods/fft.py (no dataset needed). Run: python -m pytest tests"""
import numpy as np
import pytest

from src.methods.fft import FFT1D, FFTNotch, for_category

N = 256


def grid_img(seed, defect=False):
    """2-D periodic grid + noise; optional dark blob. Returns (img, mask)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N]
    img = 0.55 + 0.25 * (np.cos(2 * np.pi * x / 16) + np.cos(2 * np.pi * y / 16)) / 2
    img = img + rng.normal(0, 0.01, img.shape)
    mask = np.zeros((N, N), bool)
    if defect:
        mask = (x - 140) ** 2 + (y - 100) ** 2 < 8**2
        img[mask] *= 0.4
    return np.clip(img, 0, 1).astype(np.float32), mask


def zipper_img(seed, defect=False):
    """Teeth repeating top to bottom (period 8) in a vertical strip + noise; optional missing teeth."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N]
    img = 0.4 + rng.normal(0, 0.01, (N, N))
    strip = (x > 100) & (x < 156)
    img[strip] += 0.3 * np.cos(2 * np.pi * y[strip] / 8)
    mask = np.zeros((N, N), bool)
    if defect:
        mask = strip & (y > 120) & (y < 140)
        img[mask] = 0.4
    return np.clip(img, 0, 1).astype(np.float32), mask


@pytest.fixture(scope="module")
def grid_method():
    return FFTNotch().fit([grid_img(s)[0] for s in range(10)])


@pytest.fixture(scope="module")
def zipper_method():
    return FFT1D().fit([zipper_img(s)[0] for s in range(10)])


def test_grid_finds_the_pattern_peaks(grid_method):
    assert grid_method.peaks.any()
    assert not grid_method.peaks[N // 2, N // 2]  # DC never notched


def test_grid_score_shape_and_type(grid_method):
    s = grid_method.score(grid_img(100)[0])
    assert s.shape == (N, N) and s.dtype == np.float32 and (s >= 0).all()


def test_grid_defect_stands_out(grid_method):
    img, mask = grid_img(200, defect=True)
    s = grid_method.score(img)
    assert s[mask].mean() > 5 * s[~mask].mean()


def test_grid_defect_image_scores_above_good(grid_method):
    good = grid_method.score(grid_img(100)[0]).max()
    bad = grid_method.score(grid_img(200, defect=True)[0]).max()
    assert bad > 2 * good


def test_accepts_rgb_uint8(grid_method):
    img = (np.dstack([grid_img(100)[0]] * 3) * 255).astype(np.uint8)
    assert grid_method.score(img).shape == (N, N)


def test_wrong_size_raises(grid_method):
    with pytest.raises(ValueError):
        grid_method.score(np.zeros((128, 128), np.float32))


def test_no_peaks_warns():
    noise = [np.random.default_rng(s).random((N, N)).astype(np.float32) for s in range(3)]
    with pytest.warns(UserWarning):
        FFTNotch().fit(noise)


def test_zipper_finds_teeth_frequency(zipper_method):
    assert zipper_method.peaks[N // 8]  # period 8 -> bin 32


def test_zipper_defect_stands_out(zipper_method):
    img, mask = zipper_img(200, defect=True)
    s = zipper_method.score(img)
    assert s.shape == (N, N)
    assert s[mask].mean() > 5 * s[~mask].mean()


def test_for_category():
    assert isinstance(for_category("grid"), FFTNotch)
    assert isinstance(for_category("carpet"), FFTNotch)
    assert isinstance(for_category("zipper"), FFT1D)
    assert for_category("grid", k=8).k == 8
    with pytest.raises(ValueError):
        for_category("wood")
