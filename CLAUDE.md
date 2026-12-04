# MVTec Anomaly Detection: classical vs deep learning

2110431 Intro to Digital Imaging · group project, 4 members · **presentation Wed 9 Dec 2026**

Full plan: `project-plan.md`. Slide template + grading criteria: `*Project_Template_2*.pptx`.

## Project in one line

Using only **good** images from MVTec AD, detect and locate defects with classical image processing
matched to each product's structure (FFT, wavelet, local statistics, polar transform, golden template),
and compare against PatchCore.

## Grading criteria (4-person team, 5 points each)

- Dataset: overview, Train/Val/Test split, sample images, class distribution chart
- Related work: **5 papers**, with a clear gap linked to our method
- Preprocessing / augmentation / noise: **3 methods**, problem-specific, with before/after images
- Model: pipeline diagram + layer-by-layer explanation with shapes + design choices
- Experiment: **baseline + 3 adjustments**, metrics table + 2 confusion matrices on Test
- Analysis: **3 success + 3 failure** examples, classical vs deep learning side by side
- Peer review + Q&A

## Open fixes in `project-plan.md`

Delete each line once fixed.

- PatchCore: add feature-map shapes (e.g. 256×256 input → layer2 32×32×512) for the layer-by-layer slide
- Title slide still lists 3 team members
- Augmentation: add one line saying why none is used (train on good images only; noise study covers robustness)

## Setup notes

- Dataset (`data/`) and outputs (`results/`) stay out of git.
- Check torch and anomalib support before choosing the Python version (3.12 is the safe guess).
- FFT starter code: `~/Chula/2026s1/CEMII/SIGNAL_CEM II_Homework6.ipynb`, Problem 4 (image FFT +
  `fftshift` + mask) and Problem 2 (magnitude-threshold mask).

## Working rules

- Priority is what is graded (list above). Cut anything else when time is short, and say what was cut.
- Tier 1 categories run end to end before Tier 2 starts; tune only after that (tiers: `project-plan.md` Section 6).
