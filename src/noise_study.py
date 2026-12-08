# Noise study (H4): fit on clean Train, score Val/Test clean vs noisy vs noisy+denoised.
# Run: uv run python -m src.noise_study   (Tier 1 categories; PatchCore fits make it take a few minutes)
# Saves results/noise/<category>.json and results/figures/noise_study.png
import json
from pathlib import Path

import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import CATEGORIES, LABELS, build, load_category
from src.evaluate import evaluate
from src.preprocess import add_noise, denoise

RESULTS = Path(__file__).resolve().parents[1] / "results"
TIER1 = CATEGORIES[:4]
METHODS = ["baseline", "baseline_prep", "specific", "specific_prep", "patchcore"]
CONDITIONS = {
    "clean": lambda img: img,
    "noisy": lambda img: add_noise(img),
    "denoised": lambda img: denoise(add_noise(img)),
}


def maps_for(method, samples, prep):
    return np.array([method.score(prep(img)) for img, _, _ in samples], np.float32)


def study(category):
    train, val, test = load_category(category)
    val_y = np.array([label for _, label, _ in val])
    test_y = np.array([label for _, label, _ in test])
    masks = np.array([mask for _, _, mask in test])
    out = {}
    for step in METHODS:
        method = build(step, category)
        method.fit(train)  # always fit on clean images
        opts = getattr(method, "evaluation_options", {})
        out[step] = {}
        for name, prep in CONDITIONS.items():
            r = evaluate(maps_for(method, val, prep), val_y, maps_for(method, test, prep), test_y, masks, **opts)
            out[step][name] = {"image_auroc": r["image_auroc"], "pixel_auroc": r["pixel_auroc"]}
    return out


def plot(results):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.6), sharey=True)
    width = 0.26
    for ax, (cat, res) in zip(axes, results.items()):
        for j, cond in enumerate(CONDITIONS):
            ax.bar(np.arange(len(METHODS)) + (j - 1) * width,
                   [res[s][cond]["image_auroc"] for s in METHODS], width, label=cond)
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_title(cat)
        ax.set_ylim(0.4, 1.02)
    axes[0].set_ylabel("Image AUROC (Test)")
    axes[-1].legend(loc="lower right", fontsize=8)
    out = RESULTS / "figures" / "noise_study.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    results = {}
    (RESULTS / "noise").mkdir(parents=True, exist_ok=True)
    for category in tqdm(TIER1, desc="noise study"):
        results[category] = study(category)
        (RESULTS / "noise" / f"{category}.json").write_text(json.dumps(results[category], indent=2))
    for cat, res in results.items():
        print(cat)
        for s in METHODS:
            print(f"  {LABELS[s]:<14}" + "  ".join(f"{c} {res[s][c]['image_auroc']:.3f}" for c in CONDITIONS))
    plot(results)


if __name__ == "__main__":
    main()
