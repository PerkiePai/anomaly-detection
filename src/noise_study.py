# Noise study (H4): fit on clean Train, score Val/Test clean vs noisy vs noisy+denoised.
# Run: uv run python -m src.noise_study   (Tier 1; the first run fits PatchCore, later runs reuse its saved memory bank)
# Saves results/noise/<category>.json and results/figures/noise_study.png
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import CATEGORIES, LABELS, build, load_category
from src.evaluate import evaluate
from src.preprocess import add_noise, denoise

RESULTS = Path(__file__).resolve().parents[1] / "results"
TIER1 = CATEGORIES[:4]
METHODS = ["baseline", "baseline_prep", "specific", "specific_prep", "patchcore"]
CONDITIONS = ["clean", "noisy", "denoised"]


def inputs(samples, first_seed):
    """The 3 versions of every image. Noise differs per image (seed = position) and is shared by all methods."""
    clean = [img for img, _, _ in samples]
    noisy = [add_noise(img, seed=first_seed + i) for i, img in enumerate(clean)]
    return {"clean": clean, "noisy": noisy, "denoised": [denoise(img) for img in noisy]}


def fit_method(step, category, train):
    """Fit on clean Train. PatchCore's memory bank takes ~1 min, so it is cached after the first run."""
    method = build(step, category)
    bank = RESULTS / "noise" / f"bank_{category}.pt"
    if step == "patchcore" and bank.exists():
        method.model.memory_bank = torch.load(bank).to(method.device)
        method.model.eval()
        return method
    method.fit(train)
    if step == "patchcore":
        torch.save(method.model.memory_bank.cpu(), bank)
    return method


def study(category):
    train, val, test = load_category(category)
    val_y = np.array([label for _, label, _ in val])
    test_y = np.array([label for _, label, _ in test])
    masks = np.array([mask for _, _, mask in test])
    val_in, test_in = inputs(val, 0), inputs(test, len(val))
    out = {}
    for step in METHODS:
        method = fit_method(step, category, train)
        out[step] = {}
        for name in CONDITIONS:
            val_maps = np.array([method.score(img) for img in val_in[name]], np.float32)
            test_maps = np.array([method.score(img) for img in test_in[name]], np.float32)
            r = evaluate(val_maps, val_y, test_maps, test_y, masks)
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
