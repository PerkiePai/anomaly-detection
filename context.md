# Member C handoff

This handoff records work on `feat/C` as of 6 December 2026. Member C owns the MVTec AD setup and shared split, the Bottle polar template, and the Transistor golden template. See the [project plan](project-plan.md) for team roles and the experiment protocol.

## Resume on another machine

Fetch `origin` and switch to `feat/C`. For an existing local branch, use `git switch feat/C` and `git pull --ff-only`. Otherwise, use `git switch --track -c feat/C origin/feat/C` after fetching.

From the repository root, use Python 3.12 in a virtual environment and make sure `curl` is available. These package versions reproduced both Val results in a fresh Python 3.12.10 environment on Windows.

```bash
python -m pip install numpy==2.2.6 opencv-python==4.13.0.92 scikit-learn==1.8.0
python scripts/setup_mvtec_ad.py --categories bottle
python -m scripts.compare_bottle_augmentation --augment
```

Omit `--augment` for the baseline alone. To download data for the next Member C task, use `python scripts/setup_mvtec_ad.py --categories transistor`. The [dataset setup guide](DATASET_SETUP.md) covers Tier 1 and the full dataset. Dataset archives, extracted data, `results/`, and the local `AGENTS.md` are ignored by Git. The comparison script prints JSON, and the verified results are recorded below.

## Dataset and loader

- [scripts/setup_mvtec_ad.py](scripts/setup_mvtec_ad.py) downloads and extracts official MVTec AD archives, verifies category files against the shared split, and skips complete categories on reruns. A fresh Bottle install and its rerun were verified. All listed files for the eight categories were verified on the previous machine.
- [splits/mvtec_ad_seed42.json](splits/mvtec_ad_seed42.json) records the fixed team split. Bottle has 209 Train, 42 Val, and 41 Test images. Train contains only good images. The original MVTec `test/` folder contains both team Val and Test samples, so use the manifest to identify each split.
- [src/data.py](src/data.py) exposes `load_split(category, split)`, which yields an RGB `uint8` image of shape `256×256×3`, a label (`0` good, `1` defective), and a binary `256×256` mask. Good images have an all-zero mask. The loader was verified across all 292 Bottle samples.

## Bottle polar template

[src/methods/polar.py](src/methods/polar.py) implements `PolarTemplate.fit(good_imgs)` and `score(image)`. It detects the outer rim with Hough circles, unwraps the bottle into polar coordinates, learns a median RGB template and typical residual variation, then maps residuals back to image coordinates. Import it from `src.methods.polar`.

The experiment uses raw anomaly maps for pooled Pixel AUROC. The image score is the maximum after Gaussian smoothing with sigma 2. The image decision threshold is chosen for max F1 on Val. For the held-out baseline Test run, the baseline Val threshold was kept fixed.

| Run | Train images | Eval images | Pixel AUROC | Image AUROC | F1 | Threshold | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline Val | 209 | 42 | 0.852775 | 0.9250 | 0.9846 | 4.30538 | 32 / 1 / 0 / 9 |
| Brightness augmentation Val | 261 | 42 | 0.852041 | 0.9250 | 0.9846 | 4.21908 | 32 / 1 / 0 / 9 |
| Baseline Test | 209 | 41 | 0.8642 | 0.9065 | 0.8923 | 4.30538 | 29 / 5 / 2 / 5 |

The smoothed peak was inside the ground-truth mask for 24 of 32 defective Val images and 28 of 31 defective Test images in the baseline. The Test false negatives at the fixed threshold were `broken_small/005.png` and `contamination/004.png`.

## Bottle brightness augmentation

[scripts/compare_bottle_augmentation.py](scripts/compare_bottle_augmentation.py) fits the baseline and, with `--augment`, fits a second model on the same 209 originals plus 52 brightness copies. It samples 25% of the normal Train images without replacement using seed 42. All RGB channels receive the same shift per copy, from −12 to −4 or +4 to +12 intensity levels, clipped to 0–255. Both fits use the same unmodified Val images and masks. The seed reproduced the same copies and rim detection succeeded on all 52 copies.

Pixel AUROC was the primary comparison. It decreased by 0.000734 on Val, while Image AUROC, F1, and the confusion matrix stayed the same. Keep the baseline Bottle configuration. The comparison tested one brightness setting on Bottle Val. The baseline result in the Test row is from the earlier held-out run.

## Open work

1. Implement the Transistor golden template in [src/methods/template.py](src/methods/template.py). The planned starting point is phase-correlation alignment, a median template fitted from normal Train images, and a continuous residual map.
2. Wire Bottle and Transistor into the shared [run.py](run.py) and [src/evaluate.py](src/evaluate.py) when the team runner and evaluator are available. Both are placeholders at this handoff. Use the standalone Bottle script to reproduce Val metrics in the meantime.
3. Fold the Bottle baseline Test results into the team comparison. Keep the exposure variation result as a separate Val experiment.
