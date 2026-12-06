"""Run the whole experiment: python run.py

For every category and every step (project-plan.md Section 4):
    fit on good Train images -> score Val and Test -> evaluate -> save -> print the result table.
Saves results/<step>/<category>/metrics.json and maps.npz (git ignores results/).
A method whose file is still empty is skipped and listed at the end.
"""
import importlib
import json
from pathlib import Path

import numpy as np

from src.data import load_split
from src.evaluate import evaluate

RESULTS = Path(__file__).parent / "results"

CATEGORIES = ["grid", "wood", "bottle", "transistor",  # Tier 1
              "carpet", "leather", "zipper", "tile"]   # Tier 2

# Step +2: the classical technique of each category, as (module in src/methods, class).
SPECIFIC = {
    "grid": ("fft", "FFTNotch"), "carpet": ("fft", "FFTNotch"), "zipper": ("fft", "FFT1D"),
    "wood": ("wavelet", "Wavelet"), "leather": ("wavelet", "Wavelet"), "tile": ("tile", "Tile"),
    "bottle": ("polar", "Polar"), "transistor": ("template", "GoldenTemplate"),
}

# The 4 experiment steps. Each gives (module, class, constructor arguments) for a category.
STEPS = {
    "baseline":   lambda c: ("baseline", "MeanDiff", {}),
    "preprocess": lambda c: ("baseline", "MeanDiff", {"preprocess": True}),
    "specific":   lambda c: (*SPECIFIC[c], {}),
    "patchcore":  lambda c: ("patchcore", "PatchCore", {}),
}


def build(step, category):
    """The method for one step and category, or None if its file has no such class yet."""
    module, name, kwargs = STEPS[step](category)
    cls = getattr(importlib.import_module(f"src.methods.{module}"), name, None)
    return cls(**kwargs) if cls else None


def score_split(method, category, split):
    maps, labels, masks = [], [], []
    for img, label, mask in load_split(category, split):
        maps.append(method.score(img))
        labels.append(label)
        masks.append(mask)
    return np.array(maps, np.float32), np.array(labels), np.array(masks)


def run_one(step, category):
    method = build(step, category)
    if method is None:
        return None
    method.fit([img for img, _, _ in load_split(category, "train")])
    val_maps, val_labels, _ = score_split(method, category, "val")
    test_maps, test_labels, test_masks = score_split(method, category, "test")
    result = evaluate(val_maps, val_labels, test_maps, test_labels, test_masks)

    out = RESULTS / step / category
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(  # float16 keeps the files small; enough for figures
        out / "maps.npz",
        val_maps=val_maps.astype(np.float16), val_labels=val_labels,
        test_maps=test_maps.astype(np.float16), test_labels=test_labels,
    )
    return result


def print_table(results):
    steps = list(STEPS)
    print(f"\n{'category':<12}" + "".join(f"{s:>20}" for s in steps))
    print(f"{'':<12}" + f"{'img / pix / F1':>20}" * len(steps))
    for c in CATEGORIES:
        row = f"{c:<12}"
        for s in steps:
            r = results.get((s, c))
            row += f"{'-':>20}" if r is None else f"{r['image_auroc']:>8.3f}/{r['pixel_auroc']:.3f}/{r['f1']:.2f}"
        print(row)


def main():
    results, skipped = {}, []
    for category in CATEGORIES:
        for step in STEPS:
            print(f"{step} / {category} ...", flush=True)
            result = run_one(step, category)
            if result is None:
                skipped.append((step, category))
            else:
                results[(step, category)] = result
    print_table(results)
    if skipped:
        print("\nskipped (method not written yet):", ", ".join(f"{s}/{c}" for s, c in skipped))


if __name__ == "__main__":
    main()
