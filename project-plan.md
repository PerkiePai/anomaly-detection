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
| 6 | Tile | Uniform with speckles | Local mean / std deviation in a 29×29 window (light flattening is the +1 row) | L03, L08, L09 |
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
| Add Gaussian noise (σ = 10) → bilateral denoise | Test robustness to a cheap camera (noise study, Section 4) | L06, L07 |

**Augmentation (rows B+2, S+2).** Extra copies of good Train images, with a recipe per category in `src/augmentation.py`
(rotation for Grid, blur for Bottle, contrast for Carpet, noise + blur for Leather, gamma for Tile, brightness + blur
for Transistor). It changes the Train set only; the method is the same as the row above. Recipes were tuned by C.

**Core techniques**

| Technique | How it works |
|---|---|
| FFT notch filter | Periodic pattern = sharp spectrum peaks. Remove peaks, inverse FFT; what remains is the defect. |
| Wavelet subbands | Split image into horizontal / vertical / diagonal detail. Grain lives in one band; energy in the others = defect. |
| Polar transform | Unwrap the round bottle into a strip, so rotation becomes a shift and template matching works. |
| Golden template | Pixel-wise median of aligned good images. Defect = \|test − template\|. |
| PatchCore (reference) | Pretrained CNN features per patch → memory bank of good patches. Score = distance to nearest neighbour. [Roth et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) |

**Design choices (tuned on Val: Wood, Leather, Tile and Carpet pick the setting with the best Val AUROC; the rest keep the starting value)**

| Component | Parameter | Start |
|---|---|---|
| Illumination flattening | Gaussian σ | 25 px |
| CLAHE | Clip limit · tile grid | 2.0 · 8×8 |
| FFT notch | Peak = magnitude > k × median (DC excluded) · notch radius | k = 10 (Carpet 5) · 3 px |
| Wavelet | Basis · levels · energy window | Wood sym4 · 5 · 5 px; Leather Haar · 4 · 3 px (scale-weighted) |
| Tile | Local window · light flattening | 29×29 · off |
| Polar transform | Centre / radius | Hough circle on good images |
| Golden template | Alignment | Phase correlation |
| Morphology | Opening · min. blob area | 3×3 · 20 px |
| Threshold | Rule (all methods) | Maximise F1 on Val |
| PatchCore | Backbone · layers · coreset · k | WideResNet-50 · layer 2+3 · 5% · 1 |

**Tools:** Python, OpenCV, NumPy, scikit-image, PyWavelets, anomalib (PatchCore), scikit-learn (metrics).

## 4. Experiment

Two axes: the **method** (B baseline, S specific, P PatchCore) and the **input** (raw, +1 = flatten + CLAHE, +2 = +1 and augmented Train). Run on Tier 1, then Tier 2 (Section 6):

| Row | Method | Input |
|---|---|---|
| B | \|test − mean good image\| → global threshold | raw |
| B+1 | same | flattening + CLAHE |
| B+2 | same | flattening + CLAHE, Train plus augmented copies |
| S | Category-specific technique (Section 2) | raw |
| S+1 | same | flattening + CLAHE |
| S+2 | same | flattening + CLAHE, Train plus augmented copies |
| P | PatchCore, deep learning reference | raw |

Each row adds one thing to the row before it, so the effect of preprocessing and of augmentation is read as a
difference on both the baseline and the specific method. The +2 rows run only where a recipe exists (not Wood, not Zipper).

On textures the mean good image is nearly flat grey (patterns are shifted), so the baseline is expected
to score low there.

**Noise study** (separate from augmentation: it changes the test input, not Train): fit on clean Train, then score
clean vs noisy vs noisy + denoised Val and Test images, for B, B+1, S, S+1 and P on Tier 1.
Code: `src/noise_study.py`. It tests H4.

**Outputs**
- Result table: 4–8 categories × 7 rows × (Image AUROC, Pixel AUROC, F1)
- Confusion matrices (image level, Test set): best classical vs PatchCore
- 3 success + 3 failure examples: classical vs PatchCore side by side
- ROC + PR curve (one category, best classical vs PatchCore): shows where AUROC and the max-F1 threshold come from. Learning aid, cut first

## 5. Hypothesis

| Categories | B | B+1 | S | P |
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
| B | Wavelet (4–5) + Tile pipeline (6) + morphology | Chen & Ren (2026) |
| C | Data download + Val/Test split + polar transform + golden template (7–8) | Zhang & Ren (2026) |
| D | Shared evaluation + naive baseline + PatchCore + noise study + result table | Pemula et al. (2025) |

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

Never cut: 5 papers, 3 preprocessing methods, baseline + 3 adjustments (B+1, S, P), 2 confusion matrices, 3 success + 3 failure examples.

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
src/augmentation.py  # C: per-category augmentation recipes (B+2 and S+2)
src/postprocess.py   # B: morphology clean-up
src/noise_study.py   # D: clean vs noisy vs denoised
src/plot.py          # D: figures for the slides (results/figures/)
src/methods/         # one file per method, owned by its author
    baseline.py  fft.py  wavelet.py  tile.py  polar.py  template.py  patchcore.py
run.py               # python run.py: asks classical or + deep learning, then which categories
results/<step>/<category>/     # metrics.json + maps.npz, kept out of git
```

## 7. Related Work

| # | Paper | How it works | Strength and evidence | Limitation | Link to our method | Full text |
|---|---|---|---|---|---|---|
| 1 | Yue et al., *Enhanced Scratch Detection for Textured Materials Based on Optimized Photometric Stereo Vision and Fast Fourier Transform–Gabor Filtering*, Applied Sciences (2024) | Uses FFT-based Gabor filtering to estimate the background texture, subtracts it, and thresholds the residual to locate scratches. | Shows the texture suppression and scratch masks on materials including fabric, leather, and wood (Sections 2.2 and 3). | Uses eight lighting angles to construct the input gradient image. The experiments target scratches. | We test whether suppressing periodic FFT peaks in a single RGB image exposes defects in Grid, Carpet, and Zipper. | [Publisher](https://www.mdpi.com/2076-3417/14/17/7812) |
| 2 | Chen & Ren, *WTCFNet for industrial defect detection using wavelet transform and cross layer feature fusion*, Scientific Reports (2026) | Separates coarse and fine signals with wavelets inside a supervised detector, then combines features across network layers. | Table 1 isolates the wavelet block. Adding it to YOLOv5s increased mAP@0.5 from 88.8% to 89.4% on NEU-DET steel. | Uses labelled defects and evaluates bounding-box detection on steel and circuit boards. | We test whether directional wavelet energy alone can produce useful pixel anomaly maps for Wood and Leather after fitting on normal images. | [Publisher PDF](https://www.nature.com/articles/s41598-025-27745-9_reference.pdf) |
| 3 | Zhang & Ren, *Line-Scan Defect Detection for Printed Laminated Films Using Multi-Template Matching and Residual-Driven Column-Band Compensation*, Sensors (2026) | Aligns images to qualified references, compensates for local displacements, and combines candidate defect masks by voting. | Table 11 holds alignment and detection settings fixed when comparing the single template with the proposed library. Instance recall rises from 69.26% to 92.95%, with a higher processing time. | Uses line-scan films and corrects deformation in the direction of film travel. Its instance metrics describe defects on that production line. | We align Bottle in polar coordinates and Transistor by phase correlation before comparing against a median template. Large residuals on normal boundaries are a failure case to check. | [Publisher](https://www.mdpi.com/1424-8220/26/20/6372) |
| 4 | Pemula, Zhang & Dabeer, *Robust AD: A Real World Benchmark Dataset For Robustness in Industrial Anomaly Detection*, CVPR Workshops (2025) | Evaluates PatchCore and other methods under real changes in pose and lighting, and synthetic corruptions on MVTec AD-C. | Table 2 reports PatchCore AUROC of 97.99% on clean MVTec AD-C and 92.75% under Gaussian noise, averaged over five runs. | The benchmark measures degradation under corruptions or capture shifts. It leaves open how much denoising would recover for our methods. | We use standard PatchCore as the reference and compare clean, noisy, and denoised inputs for the classical methods and PatchCore on the same images. | [Proceedings PDF](https://openaccess.thecvf.com/content/CVPR2025W/VAND/papers/Pemula_Robust_AD_A_Real_World_Benchmark_Dataset_For_Robustness_in_CVPRW_2025_paper.pdf) |
| 5 | Matsui & Kawamura, *A multi-filter and luminance-based framework for automated surface defect detection in industrial textured materials*, The International Journal of Advanced Manufacturing Technology (2026) | Combines rules for colour, brightness, and local contrast, with preprocessing tailored to each material. | Tests classical processing on the same MVTec AD Wood and Tile categories as our project. Reports image-level AUC of 1.000 on both under its protocol. | Uses labelled defects to select defect-specific parameters and thresholds. Its reported metrics assess image classification. | We compare a shared preprocessing step with structure-specific methods, evaluate both image scores and pixel maps, and set the image decision threshold on validation data. | [Publisher](https://link.springer.com/article/10.1007/s00170-026-18688-0) |

**Research gap.** These studies isolate useful cues under different conditions. Yue et al. extract scratches
with multi-light imaging, Chen & Ren use wavelets inside a supervised detector, and Zhang & Ren study
aligned reference images on printed films. Matsui & Kawamura evaluate material-specific rules for image
classification on Wood and Tile, while Pemula et al. measure PatchCore's sensitivity to corruption.
That evidence leaves a practical question for our dataset. How much does matching a classical method to
the product's structure improve defect detection and localization over shared preprocessing, and where
does standard PatchCore do better? We compare the baseline, baseline with preprocessing, structure-specific
methods, and PatchCore on the same held-out images using image AUROC, pixel AUROC, and F1. In our protocol,
method fitting uses good training images. Labelled validation images are used for tuning and threshold selection.

## 8. Slides and figures

Slide numbers follow `Project_Template.pptx`. Figures are drawn by `src/plot.py` into `results/figures/`.

| Slide | Content | Figure or source |
|---|---|---|
| 3 Dataset | Split, class counts, samples (good / defect / mask) | `class_distribution.png`; sample grid (to build) |
| 4 Related work | 5 papers + gap | Section 7 |
| 5 Preprocessing | Flatten, CLAHE, noise + denoise, augmentation: pipeline + before / after | `noise_study.png`; before / after samples (to build) |
| 6 to 7 Model | Pipeline per method, PatchCore layer shapes, design choices | Diagrams (Canva); Section 3 table |
| 8 Experiment | Result table + 2 confusion matrices (best classical vs PatchCore) | `heatmap.png`, `gap_to_patchcore.png`, `image_vs_pixel.png`, `confusion_matrix.png`, `runtime.png` |
| 9 Analysis, pros | 3 success examples, classical vs PatchCore | `examples.png`, `defect_recall.png` |
| 10 Analysis, cons | 3 failure examples (Zipper, Carpet, Transistor) | `examples.png` |

To build: `src/plot_samples.py` for a sample picture per method and the preprocessing before / after.
