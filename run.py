"""Run the experiment: python run.py

It asks 2 things: classical only (Baseline, +1, +2) or classical + deep learning (adds +3 PatchCore),
then which categories to run (space-separated numbers; Enter = all).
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

from src.data import load_split
from src.evaluate import evaluate

RESULTS = Path(__file__).parent / "results"

CATEGORIES = ["grid", "wood", "bottle", "transistor",  # Tier 1
              "carpet", "leather", "zipper", "tile"]   # Tier 2

# Step +2: the classical technique of each category, as (module in src/methods, class).
SPECIFIC = {
    "grid": ("fft", "FFTNotch"), "carpet": ("fft", "FFTNotch"), "zipper": ("fft", "FFT1D"),
    "wood": ("wavelet", "Wavelet"), "leather": ("wavelet", "Wavelet"), "tile": ("tile", "Tile"),
    "bottle": ("polar", "PolarTemplate"), "transistor": ("template", "GoldenTemplate"),
}

# The 4 experiment steps. Each gives (module, class, constructor arguments) for a category.
STEPS = {
    "baseline":   lambda c: ("baseline", "MeanDiff", {}),
    "preprocess": lambda c: ("baseline", "MeanDiff", {"preprocess": True}),
    "specific":   lambda c: (*SPECIFIC[c], {"category": c} if c in ("wood", "leather") else {}),
    "patchcore":  lambda c: ("patchcore", "PatchCore", {}),
}

LABELS = {"baseline": "Baseline", "preprocess": "+1 preprocess", "specific": "+2 specific", "patchcore": "+3 patchcore"}


def build(step, category):
    """The method for one step and category, or None if its file has no such class yet."""
    module, name, kwargs = STEPS[step](category)
    cls = getattr(importlib.import_module(f"src.methods.{module}"), name, None)
    return cls(**kwargs) if cls else None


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
    method.fit(train)
    t1 = time.perf_counter()
    val_maps, val_labels, _ = score_split(method, val)
    test_maps, test_labels, test_masks = score_split(method, test)
<<<<<<< HEAD
    result = evaluate(
        val_maps, val_labels, test_maps, test_labels, test_masks,
        **getattr(method, "evaluation_options", {}),
    )
=======
    t2 = time.perf_counter()
    result = evaluate(val_maps, val_labels, test_maps, test_labels, test_masks)
    result["fit_seconds"] = round(t1 - t0, 2)
    result["ms_per_image"] = round((t2 - t1) / (len(val) + len(test)) * 1000, 1)  # inference, Val + Test
>>>>>>> 5f1a29c (Feat: plot.py)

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
        return f"  {LABELS[step]:<14}skipped (method not written yet)"
    return (f"  {LABELS[step]:<14}img AUROC {result['image_auroc']:.3f}   "
            f"pix AUROC {result['pixel_auroc']:.3f}   F1 {result['f1']:.2f}   {result['ms_per_image']:.1f} ms/img")


def ask_mode():
    print("Method [default = 1]\n  1  classical (Baseline, +1, +2)\n  2  classical + deep learning (adds +3 PatchCore)")
    while True:
        text = _input("input: ") or "1"
        if text in ("1", "2"):
            return list(STEPS) if text == "2" else [s for s in STEPS if s != "patchcore"]
        print("  Type 1 or 2")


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
        with tqdm(total=len(steps), bar_format="{desc} {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt}") as bar:
            for step in steps:
                bar.set_description(f"{category:<10} {step:<10}")
                lines.append(format_line(step, run_one(step, category, data)))
                bar.update()
            bar.set_description(f"{category:<10} {'':<10}")
        print("\n".join(lines))

    if _input("\nPlot figures? [Y/n]: ").lower() not in ("n", "no"):
        from src.plot import main as make_plots  # imported here so matplotlib loads only when needed
        make_plots()


if __name__ == "__main__":
    main()
