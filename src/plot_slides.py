# Real pictures for the slides, made with our own code on MVTec images. Saves to results/slides/.
# Run: uv run python -m src.plot_slides      (needs results/ from run.py for the example slides)
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import CATEGORIES, SPECIFIC_OPTIONS, build
from src.augmentation import RECIPES
from src.augmentation import _sample_indices
from src.data import load_split
from src.evaluate import image_scores
from src.plot import best_classical, load, metrics
from src.preprocess import add_noise, clahe, denoise, flatten_illumination, to_gray_float

OUT = Path(__file__).resolve().parents[1] / "results" / "slides"
OVERLAY = (255, 0, 0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def outlined(img, mask):
    """RGB image with the ground-truth outline in red."""
    out = img.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, OVERLAY, 1)
    return out


def first_defect(category):
    return next((img, m) for img, label, m in load_split(category, "test") if label == 1)


def panels(items, name, size=2.2):
    """items: list of (title, image, cmap or None) drawn in one row."""
    fig, axes = plt.subplots(1, len(items), figsize=(size * len(items), size + 0.4))
    for ax, (title, data, cmap) in zip(axes, items):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    save(fig, name)


def s03_samples():
    # good Train image, defective Test image with outline, mask: 8 categories, 2 per row
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    for k, c in enumerate(CATEGORIES):
        good = next(iter(load_split(c, "train")))[0]
        img, mask = first_defect(c)
        r, col = divmod(k, 2)
        for j, (title, data, cmap) in enumerate([("good", good, None), ("defect", outlined(img, mask), None), ("mask", mask, "gray")]):
            ax = axes[r, col * 3 + j]
            ax.imshow(data, cmap=cmap)
            ax.set(xticks=[], yticks=[])
            ax.set_title(f"{c}: {title}" if j == 0 else title, fontsize=9, loc="left" if j == 0 else "center")
    save(fig, "s03_samples")


def s05_noise(category="wood"):
    # clean / noisy / denoised input, and the S map each one produces
    img, mask = first_defect(category)
    noisy = add_noise(img, seed=0)
    method = build("specific", category)
    method.fit([i for i, _, _ in load_split(category, "train")])
    versions = [("clean", img), ("noisy (sigma 10)", noisy), ("noisy + bilateral denoise", denoise(noisy))]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5))
    for j, (title, v) in enumerate(versions):
        axes[0, j].imshow(v)
        axes[0, j].set_title(title, fontsize=9)
        axes[1, j].imshow(method.score(v), cmap="inferno")
        axes[1, j].set_title("S map", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{category}: noise study input", fontsize=10)
    save(fig, "s05_noise")


def s05_augmentation():
    # the first augmented copy of each recipe next to its source image
    cats = list(RECIPES)
    fig, axes = plt.subplots(3, len(cats), figsize=(2.1 * len(cats), 6.6))
    for j, c in enumerate(cats):
        train = [i for i, _, _ in load_split(c, "train")]
        source = train[_sample_indices(train)[1][0]]
        copy = RECIPES[c](train)[0]
        diff = np.clip(np.abs(copy.astype(float) - source) * 10, 0, 255).astype(np.uint8)
        for r, data in enumerate([source, copy, diff]):
            axes[r, j].imshow(data)
            axes[r, j].axis("off")
        axes[0, j].set_title(c, fontsize=10)
    axes[0, 0].text(-0.05, 0.5, "original", transform=axes[0, 0].transAxes, rotation=90, ha="right", va="center")
    axes[1, 0].text(-0.05, 0.5, "augmented", transform=axes[1, 0].transAxes, rotation=90, ha="right", va="center")
    axes[2, 0].text(-0.05, 0.5, "difference x10", transform=axes[2, 0].transAxes, rotation=90, ha="right", va="center")
    save(fig, "s05_augmentation")


def s06_preprocess(category="grid"):
    img, _ = first_defect(category)
    gray = to_gray_float(img)
    light = cv2.GaussianBlur(gray, (0, 0), 25)
    flat = flatten_illumination(img)
    boosted = clahe(flat)
    fig, axes = plt.subplots(2, 4, figsize=(9, 5), gridspec_kw={"height_ratios": [3, 1.3]})
    for j, (title, data) in enumerate([("original (gray)", gray), ("lighting estimate (sigma 25)", light),
                                       ("flattened", flat), ("flattened + CLAHE", boosted)]):
        axes[0, j].imshow(data, cmap="gray")
        axes[0, j].set_title(title, fontsize=9)
        axes[0, j].axis("off")
        axes[1, j].hist(np.ravel(data), bins=60, color="#4c78a8")
        axes[1, j].set(yticks=[])
    save(fig, "s06_preprocess")


def s09_fft(category="grid"):
    train = [i for i, _, _ in load_split(category, "train")]
    method = build("specific", category)
    method.fit(train)
    img, mask = first_defect(category)
    spec = np.fft.fftshift(np.fft.fft2(to_gray_float(img)))
    logmag = np.log1p(np.abs(spec))
    notched = np.where(method.notch, 0, logmag)
    peaks = np.dstack([logmag / logmag.max()] * 3)
    peaks[method.peaks] = (1, 0, 0)
    panels([("input", to_gray_float(img), "gray"), ("log spectrum, peaks in red", peaks, None),
            ("peaks zeroed", notched, "gray"), ("inverse FFT: residual", method.score(img), "inferno"),
            ("ground truth", mask, "gray")], "s09_fft")


def s12_tile():
    train = [i for i, _, _ in load_split("tile", "train")]
    method = build("specific", "tile")
    method.fit(train)
    img, mask = first_defect("tile")
    feats = method._features(img)
    panels([("input", img, None), ("local mean", feats[..., 0], "gray"), ("local std", feats[..., 1], "gray"),
            ("S map", method.score(img), "inferno"), ("ground truth", mask, "gray")], "s12_tile")


def s13_templates():
    train = [i for i, _, _ in load_split("bottle", "train")]
    bottle = build("specific", "bottle")
    bottle.fit(train)
    img, mask = first_defect("bottle")
    circle = bottle._find_circle(img)
    strip = bottle._to_polar(img, circle if circle is not None else bottle.reference_circle)
    panels([("input", img, None), ("polar strip (angle across)", np.clip(strip.transpose(1, 0, 2), 0, 1), None),
            ("median template", np.clip(bottle.template.transpose(1, 0, 2), 0, 1), None), ("S map", bottle.score(img), "inferno"),
            ("ground truth", mask, "gray")], "s13_bottle")
    train = [i for i, _, _ in load_split("transistor", "train")]
    transistor = build("specific", "transistor")
    transistor.fit(train)
    img, mask = first_defect("transistor")
    panels([("input", img, None), ("golden template", np.clip(transistor._template, 0, 1), None),
            ("S map", transistor.score(img), "inferno"), ("ground truth", mask, "gray")], "s13_transistor")


def s14_confusion(category="grid"):
    # category-level confusion matrices on Test: best classical row vs PatchCore
    s = best_classical(category)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, step, title in zip(axes, [s, "patchcore"], [f"{category}: best classical", f"{category}: PatchCore"]):
        cm = np.array(metrics(step, category)["confusion_matrix"])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, n, ha="center", va="center", fontsize=15, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["good", "defect"], yticklabels=["good", "defect"],
               xlabel="Predicted", ylabel="True")
    save(fig, "s14_confusion")


def main():
    for fn in (s03_samples, s05_noise, s05_augmentation, s06_preprocess, s09_fft, s12_tile, s13_templates, s14_confusion):
        fn()


if __name__ == "__main__":
    main()
