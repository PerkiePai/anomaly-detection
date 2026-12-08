"""Opt-in Person B Train/Val diagnostics; never load the held-out Test split.

PowerShell: $env:PERSON_B_VALIDATE='1'; python -m unittest discover -s tests
Optionally set PERSON_B_CATEGORIES='wood' (default: wood,leather,tile).
Set PERSON_B_ABLATION='scales' for the declared depth/window ablation;
'selected' verifies the frozen factories against the original configurations.

Legacy Train/Val diagnostics: raw-map Pixel AUROC, Image AUROC from the shared
evaluator's default smoothed image score, and image F1 maximised on Val.
Val F1 is optimistic because its threshold is selected here. The 'selected'
ablation now compares the original rule with the frozen runner presets.
Every variant uses the same loaded images, preprocessing and metric protocol.
No results are written and no defaults are automatically selected.
"""
import json
import os
import time
import unittest

import cv2
import numpy as np

from src.data import load_split
from src.methods import tile, wavelet
from src.evaluate import image_scores
from src.methods.texture_presets import build_texture_method


def configurations(category):
    if os.getenv("PERSON_B_ABLATION") == "selected":
        return [("original", {}), ("selected_factory", None)]
    # A small, declared scale/window ablation after the initial comparison.
    if os.getenv("PERSON_B_ABLATION") == "scales":
        if category == "wood":
            return [("haar_level3", {"level": 3}), ("haar_level4", {"level": 4}),
                    ("robust_haar_level3", {"variant": "robust", "level": 3})]
        if category == "leather":
            return [("haar_window3", {"energy_window": 3}),
                    ("haar_window9", {"energy_window": 9}),
                    ("haar_fine_scale", {"scale_weights": (0, 1)}),
                    ("robust_haar_window3", {"variant": "robust", "energy_window": 3})]
        return [("window3", {"local_window": 3}), ("window15", {"local_window": 15}),
                ("windows5_15", {"local_windows": (5, 15)}),
                ("robust_window15", {"variant": "robust", "local_window": 15})]
    if category == "tile":
        return [
            ("baseline", {}),
            ("multiwindow", {"local_windows": (3, 9)}),
            ("robust", {"variant": "robust"}),
            ("robust_multiwindow", {"variant": "robust", "local_windows": (3, 9)}),
        ]
    return [
        ("baseline_haar", {}),
        ("baseline_db4", {"wavelet": "db4"}),
        ("robust_haar", {"variant": "robust"}),
        ("robust_haar_padded", {"variant": "robust", "padding": 16}),
        ("robust_db4_padded", {"variant": "robust", "wavelet": "db4", "padding": 16}),
    ]


@unittest.skipUnless(os.getenv("PERSON_B_VALIDATE") == "1", "opt-in real Train/Val diagnostic")
class PersonBValidation(unittest.TestCase):
    def test_fixed_train_validation_comparison(self):
        from sklearn.metrics import precision_recall_curve, roc_auc_score

        categories = os.getenv("PERSON_B_CATEGORIES", "wood,leather,tile").split(",")
        for category in categories:
            if category not in ("wood", "leather", "tile"):
                raise ValueError("Person B diagnostics cover wood, leather, tile only")
            # Deliberately enumerate these two splits only.
            train = list(load_split(category, "train"))
            validation = list(load_split(category, "val"))
            self.assertTrue(train and validation)
            self.assertTrue(all(label == 0 for _, label, _ in train))
            labels = np.array([label for _, label, _ in validation])
            masks = np.stack([mask for _, _, mask in validation])
            factory = tile.for_category if category == "tile" else wavelet.for_category
            for name, params in configurations(category):
                with self.subTest(category=category, variant=name):
                    # Freeze the original values explicitly so baseline comparisons
                    # remain reproducible when factory defaults are improved.
                    if params is not None:
                        baseline = ({"variant": "baseline", "local_window": 9} if category == "tile"
                                    else {"variant": "baseline", "wavelet": "haar", "level": 2,
                                          "energy_window": 5})
                        params = {**baseline, **params}
                    else:
                        params = {}
                    model = build_texture_method(category) if name == "selected_factory" else factory(category, **params)
                    start = time.perf_counter()
                    model.fit(image for image, _, _ in train)
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    maps = np.stack([model.score(image) for image, _, _ in validation])
                    score_ms = 1000 * (time.perf_counter() - start) / len(validation)
                    self.assertEqual(maps.shape, (len(validation), 256, 256))
                    self.assertEqual(maps.dtype, np.float32)
                    self.assertTrue(np.isfinite(maps).all())
                    self.assertGreaterEqual(float(maps.min()), 0)
                    scores = image_scores(maps)
                    precision, recall, thresholds = precision_recall_curve(labels, scores)
                    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
                    best = int(np.argmax(f1))
                    print(json.dumps({
                        "category": category, "variant": name, "params": params,
                        "train": len(train), "val": len(validation),
                        "val_good": int((labels == 0).sum()), "val_defect": int(labels.sum()),
                        "image_auroc": float(roc_auc_score(labels, scores)),
                        "pixel_auroc": float(roc_auc_score(masks.ravel(), maps.ravel())),
                        "val_f1": float(f1[best]), "val_threshold": float(thresholds[best]),
                        "fit_seconds": round(fit_seconds, 3), "score_ms": round(score_ms, 3),
                        "grain_bands": getattr(model, "grain_bands_", None),
                    }), flush=True)


if __name__ == "__main__":
    unittest.main()
