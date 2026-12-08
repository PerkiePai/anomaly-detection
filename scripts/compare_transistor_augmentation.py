"""Compare GoldenTemplate with and without Train augmentation on Transistor Val.

Run from the repository root with python -m scripts.compare_transistor_augmentation.
Use --contrast, --brightness-contrast, or --rotation to choose another augmentation.
"""

import argparse
import json

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from run import score_split
from src.augmentation import COPY_FRACTION, SEED, brightness_copies
from src.data import MANIFEST_PATH, load_split
from src.evaluate import SMOOTH_SIGMA, best_threshold, image_scores
from src.methods.template import BRIGHTNESS_OFFSETS, GoldenTemplate


CONTRAST_FACTORS = (0.90, 0.925, 0.95, 1.05, 1.075, 1.10)
CONTRAST_PIVOT = 127.5
ROTATION_DEGREES = (-1.0, 1.0)


def contrast_copies(
    images: list[NDArray[np.uint8]], *, add_brightness: bool = False
) -> list[NDArray[np.uint8]]:
    """Scale deviations from mid-gray, then optionally shift all RGB channels."""
    rng = np.random.default_rng(SEED)
    count = int(len(images) * COPY_FRACTION)
    indices = rng.choice(len(images), size=count, replace=False)
    factors = rng.choice(CONTRAST_FACTORS, size=count)
    offsets = rng.choice(BRIGHTNESS_OFFSETS, size=count) if add_brightness else np.zeros(count)
    copies = []
    for index, factor, offset in zip(indices, factors, offsets, strict=True):
        centered = images[index].astype(np.float32) - CONTRAST_PIVOT
        adjusted = centered * factor + CONTRAST_PIVOT + offset
        copies.append(np.clip(np.rint(adjusted), 0, 255).astype(np.uint8))
    return copies


def rotation_copies(images: list[NDArray[np.uint8]]) -> list[NDArray[np.uint8]]:
    """Rotate sampled images around their centers, with nearly equal counts per angle."""
    rng = np.random.default_rng(SEED)
    count = int(len(images) * COPY_FRACTION)
    indices = rng.choice(len(images), size=count, replace=False)
    angles = np.resize(ROTATION_DEGREES, count)
    rng.shuffle(angles)
    copies = []
    for index, angle in zip(indices, angles, strict=True):
        image = images[index]
        height, width = image.shape[:2]
        center = ((width - 1) / 2, (height - 1) / 2)
        transform = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, transform, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        copies.append(rotated)
    return copies


def evaluate_val(train_images, val_samples, *, misplaced=None):
    # Each experiment supplies its own training copies explicitly.
    model = GoldenTemplate(augment_brightness=False)
    model.fit(train_images)
    maps, labels, masks = score_split(model, val_samples)
    options = model.evaluation_options
    scores = image_scores(maps, top_k=options["top_k"])
    threshold = best_threshold(
        labels,
        scores,
        min_recall=options["min_recall"],
        minimize_false_positives=options["minimize_false_positives"],
    )
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics = {
        "train_images": len(train_images),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "recall": float(tp / (tp + fn)),
        "f1": float(f1_score(labels, predictions)),
        "image_auroc": float(roc_auc_score(labels, scores)),
        "pixel_auroc": float(roc_auc_score(masks.ravel() > 0, maps.ravel())),
    }
    if misplaced is not None:
        detected = int(np.count_nonzero(predictions[misplaced]))
        total = int(np.count_nonzero(misplaced))
        metrics["misplaced"] = {"detected": detected, "total": total, "recall": detected / total}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    transforms = parser.add_mutually_exclusive_group()
    transforms.add_argument("--contrast", action="store_true", help="Compare with contrast-adjusted Train copies.")
    transforms.add_argument(
        "--brightness-contrast", action="store_true", help="Apply contrast and brightness to each Train copy."
    )
    transforms.add_argument("--rotation", action="store_true", help="Rotate each Train copy by +1 or -1 degree.")
    args = parser.parse_args()

    train_images = [image for image, label, _ in load_split("transistor", "train") if label == 0]
    val_samples = list(load_split("transistor", "val"))
    misplaced = None
    if args.rotation:
        copies = rotation_copies(train_images)
        transform = {"rotation_degrees": ROTATION_DEGREES}
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        val_records = manifest["categories"]["transistor"]["val"]
        misplaced = np.array([record["defect_type"] == "misplaced" for record in val_records])
    elif args.contrast or args.brightness_contrast:
        copies = contrast_copies(train_images, add_brightness=args.brightness_contrast)
        transform = {"contrast_factors": CONTRAST_FACTORS, "contrast_pivot": CONTRAST_PIVOT}
        if args.brightness_contrast:
            transform["brightness_offsets"] = BRIGHTNESS_OFFSETS
    else:
        copies = brightness_copies(train_images, offsets=BRIGHTNESS_OFFSETS)
        transform = {"brightness_offsets": BRIGHTNESS_OFFSETS}
    baseline = evaluate_val(train_images, val_samples, misplaced=misplaced)
    augmented = evaluate_val(train_images + copies, val_samples, misplaced=misplaced)

    report = {
        "category": "transistor",
        "evaluation_split": "val",
        "val_images": len(val_samples),
        "evaluation_options": {"sigma": SMOOTH_SIGMA, **GoldenTemplate.evaluation_options},
        "augmentation": {
            "seed": SEED,
            "copy_fraction": COPY_FRACTION,
            "copies": len(copies),
            **transform,
        },
        "baseline": baseline,
        "augmented": augmented,
        "false_positive_delta": augmented["confusion_matrix"]["fp"] - baseline["confusion_matrix"]["fp"],
        "pixel_auroc_delta": augmented["pixel_auroc"] - baseline["pixel_auroc"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
