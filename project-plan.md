# Anomaly Detection for Surface & Object Defects

2110431 Intro to Digital Imaging · Group of 4 · Presentation: Wed 9 Dec 2026

## 1. Overview

**Problem.** In factory inspection, defects are rare, varied, and often never seen before, so collecting
labelled defect images is impractical.

**Goal.** Using only images of **good** products, detect *and* locate defects with **classical image
processing**, choosing the technique that fits each product's structure (periodic, directional, round,
fixed pose). Deep learning serves as a reference point, not the focus.

| Output | Meaning | Metric |
|---|---|---|
| Image score `s(x)` | Is this image defective? | Image AUROC, F1, confusion matrix |
| Pixel map `S(x)` | Where is the defect? | Pixel AUROC |

**Research questions**
1. Which image-processing technique fits which kind of product?
2. How close can classical methods get to deep learning?
3. Where do classical methods break, and why?

## 2. Dataset

**MVTec AD** · 15 categories, 5,354 high-resolution images · License: CC BY-NC-SA 4.0

Dataset source: [Bergmann et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.html).

| Split | Content | Used for |
|---|---|---|
| Train | Good images only | Templates, texture statistics, PatchCore memory bank |
| Val | 50% of MVTec test set (stratified by defect type, fixed seed) | Tuning parameters and thresholds |
| Test | Other 50% of MVTec test set | Final reported results only |

MVTec AD has no validation set, so we carve one from its test set.

**Input → output:** RGB image resized to 256×256 → anomaly map (256×256) + image score.

**8 categories**: each has structure an image technique can exploit.

| # | Category | Structure | Classical technique | Lecture |
|---|---|---|---|---|
| 1 | Grid | Periodic 2-D | FFT notch filter | L04 |
| 2 | Carpet | Periodic weave | FFT notch filter | L04 |
| 3 | Zipper | Periodic 1-D teeth | 1-D FFT along the teeth | L04 |
| 4 | Wood | Directional grain | Wavelet subbands: grain stays in one direction, defects spread to others | L05 |
| 5 | Leather | Random texture | Wavelet subbands, same as Wood | L05 |
| 6 | Tile | Uniform with speckles | Flatten light → threshold → morphology to drop speckles | L03, L08, L09 |
| 7 | Bottle | Round, top view | Polar transform (circle → strip) → template subtraction | L02 |
| 8 | Transistor | Fixed pose | Golden template subtraction → morphology | L02, L09 |

**Dataset slide checklist:** image count per split per category · defect types per category · sample grid
(good / defect / mask) · class distribution chart.

See the [dataset setup and shared split guide](DATASET_SETUP.md) for the download commands and a Python example.

## 3. Process

```
                    ┌─ Periodic (Grid, Carpet, Zipper) ─→ FFT → notch out peaks → inverse FFT ──┐
                    ├─ Texture (Wood, Leather) ─────────→ Wavelet → energy in off-grain bands ──┤
Input → Preprocess ─┼─ Uniform (Tile) ──────────────────→ Flatten light → threshold ────────────┼→ |residual| → threshold → morphology → mask + score
                    ├─ Round (Bottle) ──────────────────→ Polar transform → subtract template ──┤
                    └─ Fixed pose (Transistor) ─────────→ Subtract golden template ─────────────┘

Deep learning reference (every category):  PatchCore
```

- **Pixel score** = residual before thresholding (continuous → pixel AUROC).
- **Image score** = maximum of the smoothed anomaly map.

**Preprocessing (3 methods)**

| Method | Purpose | Lecture |
|---|---|---|
| Illumination flattening (image − large Gaussian blur) | Remove uneven lighting | L03 |
| CLAHE | Boost faint, low-contrast defects | L03 |
| Add Gaussian noise / JPEG compression → median or bilateral denoise | Test robustness to a cheap camera | L06, L07 |

**Core techniques**

| Technique | How it works |
|---|---|
| FFT notch filter | Periodic pattern = sharp spectrum peaks. Remove peaks, inverse FFT; what remains is the defect. |
| Wavelet subbands | Split image into horizontal / vertical / diagonal detail. Grain lives in one band; energy in the others = defect. |
| Polar transform | Unwrap the round bottle into a strip, so rotation becomes a shift and template matching works. |
| Golden template | Pixel-wise median of aligned good images. Defect = \|test − template\|. |
| PatchCore (reference) | Pretrained CNN features per patch → memory bank of good patches. Score = distance to nearest neighbour. [Roth et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) |

**Design choices (starting values, tuned on Val)**

| Component | Parameter | Start |
|---|---|---|
| Illumination flattening | Gaussian σ | 25 px |
| CLAHE | Clip limit · tile grid | 2.0 · 8×8 |
| FFT notch | Peak = magnitude > k × median (DC excluded) · notch radius | k = 10 · 3 px |
| Wavelet | Basis · levels · bands kept | Haar / db4 · 2 · off-grain bands |
| Polar transform | Centre / radius | Hough circle on good images |
| Golden template | Alignment | Phase correlation |
| Morphology | Opening · min. blob area | 3×3 · 20 px |
| Threshold | Rule (all methods) | Maximise F1 on Val |
| PatchCore | Backbone · layers · coreset · k | WideResNet-50 · layer 2+3 · 10% · 1 |

**Tools:** Python, OpenCV, NumPy, scikit-image, PyWavelets, anomalib (PatchCore), scikit-learn (metrics).

## 4. Experiment

**Baseline + 3 adjustments**, each run on Tier 1 categories, then Tier 2 (Section 6):

| Step | Method | Type |
|---|---|---|
| Baseline | \|test − mean good image\| → global threshold | Naive classical |
| +1 | Baseline + illumination flattening + CLAHE | Classical |
| +2 | Category-specific technique (Section 2) | Classical |
| +3 | PatchCore | Deep learning reference |

On textures the mean good image is nearly flat grey (patterns are shifted), so the baseline is expected
to score low there.

**Extra study:** each method on clean vs noisy vs denoised input (noise + denoise preprocessing).

**Outputs**
- Result table: 4–8 categories × 4 steps × (Image AUROC, Pixel AUROC, F1)
- Confusion matrices (image level, Test set): best classical vs PatchCore
- 3 success + 3 failure examples: classical vs PatchCore side by side

## 5. Hypothesis

| Categories | Baseline | +Preprocess | +Specific | PatchCore |
|---|---|---|---|---|
| Periodic (1–3) | Low | Mid | High | High |
| Directional / uniform (4–6) | Low | Mid | High | High |
| Fixed shape (7–8) | Mid | Mid | High | High |

- **H1:** Matching the technique to the structure matters more than preprocessing.
- **H2:** On categories 1–8, the best classical method is within 5 image-AUROC points of PatchCore.
- **H3:** Classical methods fail on defects that barely break the structure (colour-only defects, scratches along the grain); these become the failure examples.
- **H4:** Denoising recovers most of the score lost to noise for classical methods.

## 6. Work Plan

**Roles**

| Member | Owns | Paper |
|---|---|---|
| A | FFT pipelines (1–3) + preprocessing (flattening, CLAHE) | Yue et al. (2024) |
| B | Wavelet (4–5) + Tile pipeline (6) + morphology | Saleh et al. (2024) |
| C | Data download + Val/Test split + polar transform + golden template (7–8) | Wu et al. (2024) |
| D | Shared evaluation + naive baseline + PatchCore + noise study + result table | Jiang et al. (2024) |

Everyone reviews Matsui & Kawamura (2026) as the shared paper on classical inspection of MVTec AD Wood and Tile.

**Tiers** (cost comes from distinct techniques, not categories)

- **Tier 1, must finish:** Grid (FFT), Wood (wavelet), Bottle (polar), Transistor (golden template), each with
  baseline and PatchCore. This alone fills every graded slide.
- **Tier 2, if time allows:** Carpet and Leather first (reuse Tier 1 code), then Zipper and Tile (new code).
- Tier 1 runs end to end before anyone starts Tier 2; tune only after that.

**Timeline** (work starts Sun 6 Dec)

- **Sun 6:** team meeting · C shares data + split · D shares env + `evaluate.py` · A, B share preprocessing and morphology functions
- **Mon 7:** Tier 1 end to end, then Tier 2
- **Tue 8:** thresholds on Val, final numbers on Test, pick examples, finish slides
- **Wed 9:** presentation

**Cut if time runs out** (first item first)

1. Noise study on every method. Keep only the noise before/after images for the Preprocessing slide.
2. Parameter tuning. Keep the starting values; still pick thresholds on Val.
3. Tier 2 categories.

Never cut: 5 papers, 3 preprocessing methods, baseline + 3 adjustments, 2 confusion matrices, 3 success + 3 failure examples.

**Shared code**

Every method fits one interface, so `evaluate.py` scores them all the same way. There is no training loop:
classical methods compute statistics from good Train images; PatchCore builds its memory bank in one pass.
Image score (max of smoothed map) and threshold (max F1 on Val) are computed once, in `evaluate.py`.

```python
class Method:
    def fit(self, good_imgs): ...            # template / statistics / memory bank
    def score(self, img) -> np.ndarray: ...  # 256×256 float map, higher = more anomalous
```

```
src/data.py          # C & D: load a category, Train / Val / Test split
src/evaluate.py      # D: maps -> Image AUROC, Pixel AUROC, F1, confusion matrix
src/preprocess.py    # A: illumination flattening, CLAHE, noise + denoise
src/postprocess.py   # B: morphology clean-up
src/methods/         # one file per method, owned by its author
    baseline.py  fft.py  wavelet.py  tile.py  polar.py  template.py  patchcore.py
run.py               # python run.py --method fft --category grid
results/<method>/<category>/   # saved maps, kept out of git
```

## 7. Related Work

| # | Paper | Method and evidence | Limitation | Connection to our project | Source |
|---|---|---|---|---|---|
| 1 | Yue et al., *Enhanced Scratch Detection for Textured Materials Based on Optimized Photometric Stereo Vision and Fast Fourier Transform–Gabor Filtering*, Applied Sciences (2024) | Estimates the texture background with FFT-based Gabor filtering, subtracts it, and thresholds the residual. Examples include fabric, leather, and wood. | Uses images from eight lighting angles and focuses on scratches. | Motivates suppressing background texture before scoring defects. Our Grid, Carpet, and Zipper pipelines test FFT notch filters on single images. | [DOI](https://doi.org/10.3390/app14177812) |
| 2 | Saleh et al., *Textile Inspection Based on À trous Wavelet Transform*, Wireless Personal Communications (2024) | Uses à trous wavelet subbands and row/column energy thresholds to highlight textile defects. Evaluates on three datasets, including DAGM dataset 4. | Evaluates textile and benchmark textures. The publisher provides a public abstract and figures, with full text through subscription. | Motivates multiscale subband energy for Wood and Leather. Our experiment tests directional detail bands with Haar/db4 and pixel-level scores. | [DOI](https://doi.org/10.1007/s11277-024-10958-y) |
| 3 | Wu et al., *An Improvement Method for Improving the Surface Defect Detection of Industrial Products Based on Contour Matching Algorithms*, Sensors (2024) | Uses a three-level image pyramid to match contours and estimate object position and angle. Tests bottle caps and other parts under different lighting conditions. | Evaluates contour matching on its own samples, with matching accuracy, precision, and recall. | Motivates alignment before comparing a Bottle or Transistor image with a normal reference. We test polar unwrapping and pixel-wise template subtraction. | [DOI](https://doi.org/10.3390/s24123932) |
| 4 | Jiang et al., *FR-PatchCore: An Industrial Anomaly Detection Method for Improving Generalization*, Sensors (2024) | Extends PatchCore with learned feature alignment. Table 1 includes both standard PatchCore and FR-PatchCore on MVTec AD, with image and pixel AUROC. | The extension adds training and scores slightly below the paper's PatchCore baseline on some categories, including Bottle and Leather. | Helps discuss how pose variation affects the PatchCore reference and compare its failure cases with template-based methods. | [DOI](https://doi.org/10.3390/s24051368) |
| 5 | Matsui & Kawamura, *A multi-filter and luminance-based framework for automated surface defect detection in industrial textured materials*, The International Journal of Advanced Manufacturing Technology (2026) | Combines colour, brightness, and local contrast cues. Reports an image-level AUC of 1.000 for both Wood and Tile on the authors' splits. | Uses labelled defects to select parameters and thresholds, and evaluates image-level classification. | Tests material-specific classical processing on two of our categories. Useful for discussing colour-only defects, threshold calibration, and the difference between classifying an image and locating a defect. | [DOI](https://doi.org/10.1007/s00170-026-18688-0) |

**Project question.** Matsui & Kawamura show how material-specific rules can classify Wood and Tile.
We test how far that design principle extends across periodic textures, other textured surfaces, and
objects with stable geometry. We fit each classical method on good images, tune on validation data,
and compare with standard PatchCore on the same held-out images using image AUROC, pixel AUROC, and F1.
