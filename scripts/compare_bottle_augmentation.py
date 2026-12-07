"""Compare Bottle validation metrics with optional Train brightness augmentation.

Run from the repository root with python -m scripts.compare_bottle_augmentation
and add --augment to include the augmented run alongside the baseline.
"""

import argparse
import json
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score

from src.data import load_split
from src.methods.polar import PolarTemplate


SEED = 42
COPY_FRACTION = 0.25
BRIGHTNESS_OFFSETS = (*range(-12, -3), *range(4, 13))
IMAGE_SCORE_SIGMA = 2.0


def brightness_copies(images: list[NDArray[np.uint8]]) -> list[NDArray[np.uint8]]:
    """Sample normal Train images without replacement and shift all RGB channels equally."""
    rng = np.random.default_rng(SEED)
    count = int(len(images) * COPY_FRACTION)
    indices = rng.choice(len(images), size=count, replace=False)
    offsets = rng.choice(BRIGHTNESS_OFFSETS, size=count)
    return [
        np.clip(images[index].astype(np.int16) + offset, 0, 255).astype(np.uint8)
        for index, offset in zip(indices, offsets, strict=True)
    ]


def evaluate(
    train_images: list[NDArray[np.uint8]],
    val_samples: list[tuple[NDArray[np.uint8], int, NDArray[np.uint8]]],
) -> dict:
    model = PolarTemplate()
    start = perf_counter()
    model.fit(train_images)
    fit_seconds = perf_counter() - start

    labels = []
    masks = []
    image_scores = []
    pixel_scores = []
    for image, label, mask in val_samples:
        anomaly_map = model.score(image)
        smoothed = cv2.GaussianBlur(anomaly_map, (0, 0), IMAGE_SCORE_SIGMA)
        labels.append(label)
        masks.append(mask)
        image_scores.append(smoothed.max())
        pixel_scores.append(anomaly_map)

    scores = np.asarray(image_scores)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision/recall point has no decision threshold.
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=precision + recall > 0,
    )
    best = int(np.argmax(f1))
    threshold = thresholds[best]
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()

    return {
        "train_images": len(train_images),
        "fit_seconds": fit_seconds,
        "pixel_auroc": float(roc_auc_score(np.stack(masks).ravel(), np.stack(pixel_scores).ravel())),
        "image_auroc": float(roc_auc_score(labels, scores)),
        "f1": float(f1[best]),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--augment", action="store_true", help="Also evaluate Train with brightness copies.")
    args = parser.parse_args()

    train_images = [image for image, label, _ in load_split("bottle", "train") if label == 0]
    val_samples = list(load_split("bottle", "val"))
    baseline = evaluate(train_images, val_samples)
    report = {
        "category": "bottle",
        "evaluation_split": "val",
        "val_images": len(val_samples),
        "image_score_gaussian_sigma": IMAGE_SCORE_SIGMA,
        "baseline": baseline,
    }
    if args.augment:
        copies = brightness_copies(train_images)
        augmented = evaluate(train_images + copies, val_samples)
        report["augmentation"] = {
            "seed": SEED,
            "copy_fraction": COPY_FRACTION,
            "copies": len(copies),
            "brightness_offsets": BRIGHTNESS_OFFSETS,
        }
        report["augmented"] = augmented
        report["pixel_auroc_delta"] = augmented["pixel_auroc"] - baseline["pixel_auroc"]

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
