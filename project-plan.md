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
| PatchCore (reference) | Pretrained CNN features per patch → memory bank of good patches. Score = distance to nearest neighbour. |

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
| A | FFT pipelines (1–3) + preprocessing (flattening, CLAHE) | Tsai & Hsieh 1999 |
| B | Wavelet (4–5) + Tile pipeline (6) + morphology | Tsai & Hsiao 2001 |
| C | Data download + Val/Test split + polar transform + golden template (7–8) | Jing, Chen & Li 2015 |
| D | Shared evaluation + naive baseline + PatchCore + noise study + result table | Roth et al. 2022 |

Everyone reads Bergmann et al. 2019 (the dataset paper).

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

| # | Paper | What it does | Strength | Limitation | Our use |
|---|---|---|---|---|---|
| 1 | Bergmann, Fauser, Sattlegger & Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019, pp. 9592–9600 · [PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf) | Industrial dataset: train on good only, test with pixel masks | Real products, standard benchmark | Controlled lab lighting and pose | Dataset + metrics |
| 2 | Tsai & Hsieh, *Automated surface inspection for directional textures*, Image and Vision Computing 18(1), 1999, pp. 49–62 · [DOI](https://doi.org/10.1016/S0262-8856(99)00009-8) | Finds high-energy frequency lines (1-D Hough), zeroes them, inverse FFT; defects remain | Global, no training, fast | Needs line / periodic texture | FFT for 1–3 |
| 3 | Tsai & Hsiao, *Automatic surface inspection using wavelet reconstruction*, Pattern Recognition 34(6), 2001 · [DOI](https://doi.org/10.1016/S0031-3203(00)00071-6) | Rebuilds image from chosen wavelet subbands to remove texture, then threshold | Multiresolution; tested on wood, leather, textiles | Band and level choice is manual | Wavelet for 4–5 |
| 4 | Jing, Chen & Li, *Automatic Defect Detection of Patterned Fabric via Combining the Optimal Gabor Filter and Golden Image Subtraction*, J. Fiber Bioengineering & Informatics 8(2), 2015, pp. 229–239 · [Link](https://www.global-sci.com/JFBI/article/view/15636) | Gabor filter (tuned by genetic algorithm) + subtract a golden reference image | Simple; 96.3% detection rate | Needs alignment; small test set (180 images) | Template for 7–8 |
| 5 | Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022 · [PDF](https://arxiv.org/pdf/2106.08265) | Pretrained patch features + memory bank + nearest-neighbour score | Up to 99.6% image AUROC on MVTec AD, no training | Needs a pretrained CNN, GPU helps; hard to explain | Deep learning reference |

**Gap.** Classical papers each test one technique on their own data; deep learning papers report on MVTec AD
but skip classical baselines. This project compares structure-matched classical techniques with PatchCore
side by side, on the same benchmark and metrics.
