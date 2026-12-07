"""Shared evaluation: anomaly maps -> Image AUROC, Pixel AUROC, F1, confusion matrix.
Every method gives one 256x256 float map per image (higher = more anomalous). This file turns
those maps into the result-table numbers the same way for every method:
    image score  max or top-k mean of the Gaussian-smoothed map
    threshold    picked on Val by maximum F1 or minimum false positives with a recall floor
    reported     Image AUROC, Pixel AUROC, F1, confusion matrix, all on Test
Pixel AUROC uses the raw maps (no smoothing, no threshold)

Usage:
    result = evaluate(val_maps, val_labels, test_maps, test_labels, test_masks)
"""
import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve

SMOOTH_SIGMA = 4  # px, Gaussian smoothing before taking the max

def image_scores(maps, sigma=SMOOTH_SIGMA, *, top_k=1):
    """Average the highest-scoring pixels in each smoothed map."""
    if not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    scores = []
    for anomaly_map in maps:
        smoothed = cv2.GaussianBlur(np.asarray(anomaly_map, np.float32), (0, 0), sigma)
        if top_k > smoothed.size:
            raise ValueError("top_k cannot exceed the number of pixels in an anomaly map")
        if top_k == 1:
            scores.append(smoothed.max())
        else:
            split = smoothed.size - top_k
            highest = np.partition(smoothed.ravel(), split)[split:]
            scores.append(highest.mean(dtype=np.float64))
    return np.array(scores)


def best_threshold(labels, scores, *, min_recall=None, minimize_false_positives=False):
    """Choose a Val threshold, breaking minimum-FP ties by higher recall."""
    if min_recall is not None:
        if not 0 <= min_recall <= 1:
            raise ValueError("min_recall must be between 0 and 1")
        if min_recall > 0 and not np.any(np.asarray(labels) == 1):
            raise ValueError("A positive min_recall requires defective Val images")
    if minimize_false_positives:
        if min_recall is None or min_recall == 0:
            raise ValueError("Minimizing false positives requires a positive min_recall")
        if not np.any(np.asarray(labels) == 0):
            raise ValueError("Minimizing false positives requires good Val images")
        fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
        feasible = recall >= min_recall
        fewest_fp = fpr[feasible].min()
        # ROC thresholds descend, so the last threshold tied on FP has the highest recall.
        return float(thresholds[feasible & (fpr == fewest_fp)][-1])
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision/recall point has no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if min_recall is not None:
        f1 = np.where(recall >= min_recall, f1, -np.inf)
    return float(thresholds[np.argmax(f1)])


def evaluate(
    val_maps, val_labels, test_maps, test_labels, test_masks, sigma=SMOOTH_SIGMA,
    *, min_recall=None, minimize_false_positives=False, top_k=1,
):
    """Pick the threshold on Val, report every metric on Test.
    val_maps, test_maps: sequences of (H, W) float maps
    val_labels, test_labels: 0 = good, 1 = defective
    test_masks: sequence of (H, W) ground-truth masks (nonzero = defect)
    min_recall: optional lower bound for image-level recall on Val
    minimize_false_positives: select the fewest false positives on Val instead of maximizing F1
    top_k: number of high-scoring pixels averaged for the image score
    """
    threshold = best_threshold(
        np.asarray(val_labels), image_scores(val_maps, sigma, top_k=top_k),
        min_recall=min_recall, minimize_false_positives=minimize_false_positives,
    )

    test_labels = np.asarray(test_labels)
    test_scores = image_scores(test_maps, sigma, top_k=top_k)
    pred = (test_scores >= threshold).astype(int)

    pixel_scores = np.asarray(test_maps, np.float32).ravel()
    pixel_truth = (np.asarray(test_masks) > 0).ravel()

    return {
        "image_auroc": float(roc_auc_score(test_labels, test_scores)),
        "pixel_auroc": float(roc_auc_score(pixel_truth, pixel_scores)),
        "f1": float(f1_score(test_labels, pred, zero_division=0)),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(test_labels, pred, labels=[0, 1]).tolist(),  # [[TN, FP], [FN, TP]]
    }
