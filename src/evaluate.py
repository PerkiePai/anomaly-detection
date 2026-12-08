"""Shared evaluation: anomaly maps -> Image AUROC, Pixel AUROC, F1, confusion matrix.
Every method gives one 256x256 float map per image (higher = more anomalous). This file turns
those maps into the result-table numbers the same way for every method:
    image score  max of the Gaussian-smoothed map
    threshold    the image score that maximises F1 on Val
    reported     Image AUROC, Pixel AUROC, F1, confusion matrix, all on Test
Pixel AUROC uses the raw maps (no smoothing, no threshold)

Usage:
    result = evaluate(val_maps, val_labels, test_maps, test_labels, test_masks)
"""
import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_auc_score

SMOOTH_SIGMA = 4  # px, Gaussian smoothing before taking the max

def image_scores(maps, sigma=SMOOTH_SIGMA):  # maps: sequence of (H, W) arrays
    # image + gaussian smoothing with sigma -> isDefect score
    return np.array([cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), sigma).max() for m in maps])
def best_threshold(labels, scores): # Maximize F1 score
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])  # the last (precision=1, recall=0) point has no threshold
def evaluate(val_maps, val_labels, test_maps, test_labels, test_masks, sigma=SMOOTH_SIGMA):
    """Pick the threshold on Val, report every metric on Test.
    val_maps, test_maps: sequences of (H, W) float maps
    val_labels, test_labels: 0 = good, 1 = defective
    test_masks: sequence of (H, W) ground-truth masks (nonzero = defect)
    """
    # thresh maximize F1 score of val dataset
    threshold = best_threshold(np.asarray(val_labels), image_scores(val_maps, sigma)) 

    test_labels = np.asarray(test_labels)
    test_scores = image_scores(test_maps, sigma)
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
