"""Debug the FFT-notch idea on MVTec AD Grid (or a synthetic grid) before the shared split exists.

For each image it saves one PNG with 5 panels:
    image | log spectrum + detected peaks | spectrum after notching | residual map | ground-truth mask

Layout expected under --root (the standard MVTec AD layout, e.g. data/grid):
    train/good/*.png
    test/good/*.png
    test/<defect>/*.png
    ground_truth/<defect>/*_mask.png

This is for eyeballing only. Do NOT tune k / radius on these images or quote the printed
scores as results: Val and Test come from the shared split file (C), not from here.

Examples:
    python scripts/explore_grid_fft.py --synthetic
    python scripts/explore_grid_fft.py --root data/grid
    python scripts/explore_grid_fft.py --root data/grid --k 8 --radius 4 --show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

SIZE = 256


# ----------------------------------------------------------------------------- data
def load_gray(path: Path, size: int = SIZE) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_mask(path: Path | None, size: int = SIZE) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return m > 0


def synthetic_grid(size: int = SIZE, defect: bool = False, seed: int = 0):
    """A periodic grid with mild noise, optionally with one blemish. Returns (img, mask)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    period = 16
    img = 0.55 + 0.25 * (np.cos(2 * np.pi * x / period) + np.cos(2 * np.pi * y / period)) / 2
    img = img + rng.normal(0, 0.01, img.shape)
    mask = np.zeros((size, size), bool)
    if defect:
        cx, cy = rng.integers(60, size - 60, 2)
        blob = (x - cx) ** 2 + (y - cy) ** 2 < 8**2
        img[blob] = img[blob] * 0.4
        mask |= blob
    return np.clip(img, 0, 1).astype(np.float32), mask


def collect(root: Path, n_train: int, n_per_type: int):
    """Return (train_imgs, test_items); test_items = [(name, img, mask_or_None, label)]."""
    train_paths = sorted((root / "train" / "good").glob("*.png"))[:n_train]
    if not train_paths:
        raise SystemExit(f"No images in {root / 'train' / 'good'}. Check --root (MVTec layout).")
    train = [load_gray(p) for p in train_paths]

    items = []
    for d in sorted(p for p in (root / "test").iterdir() if p.is_dir()):
        for p in sorted(d.glob("*.png"))[:n_per_type]:
            mask = None
            if d.name != "good":
                mask = load_mask(root / "ground_truth" / d.name / f"{p.stem}_mask.png")
            items.append((f"{d.name}_{p.stem}", load_gray(p), mask, d.name))
    return train, items


# ----------------------------------------------------------------------------- method
def spectrum(img: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(img))


def disk(radius: int) -> np.ndarray:
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2 <= radius**2).astype(np.uint8)


def fit_notch(train: list[np.ndarray], k: float, radius: float, dc_radius: float):
    """Find peaks of the mean magnitude spectrum of good images and grow them into a notch mask.

    Peak = magnitude > k * median magnitude, DC neighbourhood excluded.
    Returns (notch_mask, peaks, mean_log_magnitude).
    """
    mean_mag = np.mean([np.abs(spectrum(im)) for im in train], axis=0)
    peaks = mean_mag > k * np.median(mean_mag)

    h, w = mean_mag.shape
    yy, xx = np.mgrid[0:h, 0:w]
    peaks &= (xx - w // 2) ** 2 + (yy - h // 2) ** 2 > dc_radius**2

    notch = cv2.dilate(peaks.astype(np.uint8), disk(radius)).astype(bool)
    return notch, peaks, np.log1p(mean_mag)


def score_map(img: np.ndarray, notch: np.ndarray, blur_sigma: float = 2.0):
    """Zero the notch bins, inverse FFT. What is left is non-periodic = defect candidates."""
    f = spectrum(img)
    f_notched = np.where(notch, 0, f)
    rec = np.fft.ifft2(np.fft.ifftshift(f_notched)).real
    residual = np.abs(rec - np.median(rec)).astype(np.float32)  # abs residual -> pixel score
    smooth = cv2.GaussianBlur(residual, (0, 0), blur_sigma)
    return residual, smooth, np.log1p(np.abs(f_notched))


# ----------------------------------------------------------------------------- plotting
def save_panel(out: Path, name: str, img, notch, peaks, smooth, spec_after, mask, score, show):
    import matplotlib.pyplot as plt

    spec_before = np.log1p(np.abs(spectrum(img)))
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))

    ax[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title(f"{name}")

    ax[1].imshow(spec_before, cmap="magma")
    ys, xs = np.nonzero(peaks)
    ax[1].scatter(xs, ys, s=10, facecolors="none", edgecolors="cyan", linewidths=0.6)
    ax[1].set_title(f"log spectrum + {int(peaks.sum())} peaks")

    ax[2].imshow(spec_after, cmap="magma", vmin=spec_before.min(), vmax=spec_before.max())
    ax[2].set_title(f"after notch ({int(notch.sum())} bins zeroed)")

    ax[3].imshow(smooth, cmap="inferno")
    ax[3].set_title(f"residual map, max={score:.4f}")

    if mask is not None:
        ax[4].imshow(mask, cmap="gray")
        ax[4].set_title("ground-truth mask")
    else:
        ax[4].text(0.5, 0.5, "no mask\n(good image)", ha="center", va="center")
        ax[4].set_title("ground-truth mask")

    for a in ax:
        a.axis("off")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/grid"), help="MVTec category folder")
    ap.add_argument("--synthetic", action="store_true", help="use a generated grid, no dataset needed")
    ap.add_argument("--out", type=Path, default=Path("results/explore_grid_fft"))
    ap.add_argument("--n-train", type=int, default=20, help="good train images used to find peaks")
    ap.add_argument("--n-per-type", type=int, default=2, help="test images per defect type (and good)")
    ap.add_argument("--k", type=float, default=10.0, help="peak = magnitude > k * median (plan: 10)")
    ap.add_argument("--radius", type=float, default=3.0, help="notch radius in px (plan: 3)")
    ap.add_argument("--dc-radius", type=float, default=3.0, help="ignore peaks this close to DC")
    ap.add_argument("--blur", type=float, default=2.0, help="Gaussian sigma smoothing the residual")
    ap.add_argument("--show", action="store_true", help="open each figure (needs a GUI backend)")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    if args.synthetic:
        train = [synthetic_grid(seed=s)[0] for s in range(10)]
        items = [("synthetic_good", *synthetic_grid(seed=100), "good")]
        items += [(f"synthetic_defect_{i}", *synthetic_grid(defect=True, seed=200 + i), "defect") for i in range(3)]
    else:
        train, items = collect(args.root, args.n_train, args.n_per_type)

    notch, peaks, _ = fit_notch(train, args.k, args.radius, args.dc_radius)
    print(f"fit on {len(train)} good images: {int(peaks.sum())} peak bins, {int(notch.sum())} bins notched")
    if peaks.sum() == 0:
        print("WARNING: no peaks found. Lower --k, or check the images are really periodic.")

    print("\nscore = max of smoothed residual (debug only, NOT a result; no threshold, no metrics)")
    for name, img, mask, label in items:
        _, smooth, spec_after = score_map(img, notch, args.blur)
        score = float(smooth.max())
        path = save_panel(args.out, name, img, notch, peaks, smooth, spec_after, mask, score, args.show)
        print(f"  {label:<20} {name:<28} score={score:.4f}  -> {path}")


if __name__ == "__main__":
    main()
