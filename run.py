"""Run the experiment: python run.py

It asks which methods to run (classical, + PatchCore, or PatchCore only), then which categories
(space-separated numbers; Enter = all). Rows: B baseline, S category-specific, P PatchCore;
+1 = flatten light + CLAHE, +2 = +1 and extra augmented Train images (only categories with a recipe).
For each chosen category and step (project-plan.md Section 4):
    fit on good Train images -> score Val and Test -> evaluate -> save.
Each category has its own progress bar, then its results are printed together.
Saves results/<step>/<category>/metrics.json and maps.npz (git ignores results/);
metrics.json also holds the confusion matrix and timing (fit seconds, ms per image).
At the end it offers to draw the figures (src/plot.py); default = yes.
A method whose file is still empty shows as "skipped".
"""
import importlib
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.augmentation import RECIPES, augment
from src.data import load_split
from src.evaluate import evaluate
from src.preprocess import Preprocessed

RESULTS = Path(__file__).parent / "results"

CATEGORIES = ["grid", "wood", "bottle", "transistor",  # Tier 1
              "carpet", "leather", "zipper", "tile"]   # Tier 2

# Step +2: the classical technique of each category, as (module in src/methods, class).
SPECIFIC = {
    "grid": ("fft", "FFTNotch"), "carpet": ("fft", "FFTNotch"), "zipper": ("fft", "FFT1D"),
    "wood": ("wavelet", "Wavelet"), "leather": ("wavelet", "Wavelet"), "tile": ("tile", "Tile"),
    "bottle": ("polar", "PolarTemplate"), "transistor": ("template", "GoldenTemplate"),
}

SPECIFIC_OPTIONS = {"wood": {"category": "wood"}, "leather": {"category": "leather"}, "carpet": {"k": 5}}  # carpet k tuned on Val

# Each step: (method, preprocess, augment). method "base" = MeanDiff, "specific" = SPECIFIC[category].
STEPS = {
    "baseline":          ("base", False, False),
    "baseline_prep":     ("base", True, False),
    "baseline_prep_aug": ("base", True, True),
    "specific":          ("specific", False, False),
    "specific_prep":     ("specific", True, False),
    "specific_prep_aug": ("specific", True, True),
    "patchcore":         ("patchcore", False, False),
}

LABELS = {
    "baseline": "B", "baseline_prep": "B+1", "baseline_prep_aug": "B+2",
    "specific": "S", "specific_prep": "S+1", "specific_prep_aug": "S+2", "patchcore": "P",
}


def build(step, category):
    """Build the method for a step and category; None if it does not exist (empty file, no augmentation recipe)."""
    kind, prep, aug = STEPS[step]
    if aug and category not in RECIPES:
        return None
    module, name, kwargs = {
        "base": ("baseline", "MeanDiff", {}),
        "specific": (*SPECIFIC[category], SPECIFIC_OPTIONS.get(category, {})),
        "patchcore": ("patchcore", "PatchCore", {}),
    }[kind]
    cls = getattr(importlib.import_module(f"src.methods.{module}"), name, None)
    if cls is None:
        return None
    method = cls(**kwargs)
    return Preprocessed(method) if prep else method


def load_category(category):
    """Read a category's images once; every step reuses them (PNG decoding is the slow part)."""
    train = [img for img, _, _ in load_split(category, "train")]
    val = list(load_split(category, "val"))
    test = list(load_split(category, "test"))
    return train, val, test


def score_split(method, samples):
    maps = np.array([method.score(img) for img, _, _ in samples], np.float32)
    labels = np.array([label for _, label, _ in samples])
    masks = np.array([mask for _, _, mask in samples])
    return maps, labels, masks


def run_one(step, category, data):
    method = build(step, category)
    if method is None:
        return None
    train, val, test = data
    t0 = time.perf_counter()
    if STEPS[step][2]:
        train = augment(category, train)
    method.fit(train)
    t1 = time.perf_counter()
    val_maps, val_labels, _ = score_split(method, val)
    test_maps, test_labels, test_masks = score_split(method, test)
    t2 = time.perf_counter()
    result = evaluate(val_maps, val_labels, test_maps, test_labels, test_masks)
    result["fit_seconds"] = round(t1 - t0, 2)
    result["ms_per_image"] = round((t2 - t1) / (len(val) + len(test)) * 1000, 1)  # inference, Val + Test

    out = RESULTS / step / category
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(  # float16 keeps the files small; enough for figures
        out / "maps.npz",
        val_maps=val_maps.astype(np.float16), val_labels=val_labels,
        test_maps=test_maps.astype(np.float16), test_labels=test_labels,
    )
    return result


def format_line(step, result):
    if result is None:
        return f"  {LABELS[step]:<5}skipped (method not written yet)"
    return (f"  {LABELS[step]:<5}img AUROC {result['image_auroc']:.3f}   "
            f"pix AUROC {result['pixel_auroc']:.3f}   F1 {result['f1']:.2f}   {result['ms_per_image']:.1f} ms/img")


def ask_mode():
    classical = [s for s in STEPS if s != "patchcore"]
    print("B = baseline, S = category-specific, P = PatchCore\n"
          "+1 = flatten light + CLAHE, +2 = +1 and extra augmented Train images\n"
          "\nWhich methods? [default = 1]\n"
          "  1  classical only: B, B+1, B+2, S, S+1, S+2\n"
          "  2  classical + deep learning: all of 1, plus P\n"
          "  3  deep learning only: P")
    while True:
        text = _input("input: ") or "1"
        if text in ("1", "2", "3"):
            return {"1": classical, "2": list(STEPS), "3": ["patchcore"]}[text]
        print("  Type 1, 2 or 3")


def ask_categories():
    print("\nCategory [default = all]")
    for i, c in enumerate(CATEGORIES, 1):
        print(f"  {i}  {c}" + ("   (Tier 1)" if i <= 4 else ""))
    print("example: 1 3 5")
    while True:
        text = _input("input: ")
        if not text:
            return [(c, i) for i, c in enumerate(CATEGORIES, 1)]
        if all(t.isdigit() and 1 <= int(t) <= len(CATEGORIES) for t in text.split()):
            return [(CATEGORIES[i - 1], i) for i in sorted({int(t) for t in text.split()})]
        print(f"  Type numbers from 1 to {len(CATEGORIES)}, e.g. 1 3 5")


def _input(prompt):
    try:
        return input(prompt).strip()
    except EOFError:  # no keyboard (piped input): take the default
        return ""


def main():
    steps = ask_mode()
    categories = ask_categories()

    for category,i in categories:
        print("====================================")
        print(f"Preparing {category}...")
        data = load_category(category)
        lines = [category.upper() + f" {i}"]
        category_steps = [step for step in steps if not STEPS[step][2] or category in RECIPES]
        with tqdm(total=len(category_steps), bar_format="{desc} {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt}") as bar:
            for step in category_steps:
                bar.set_description(f"{category:<10} {LABELS[step]:<5}")
                lines.append(format_line(step, run_one(step, category, data)))
                bar.update()
            bar.set_description(f"{category:<10} {'':<10}")
        print("\n".join(lines))

    if _input("\nPlot figures? [Y/n]: ").lower() not in ("n", "no"):
        from src.plot import main as make_plots  # imported here so matplotlib loads only when needed
        make_plots()


if __name__ == "__main__":
    main()
