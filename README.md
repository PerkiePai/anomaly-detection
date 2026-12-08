# Anomaly Detection
MV-tec dataset

## Setup

1. Install uv (once per machine)
   ```bash
   # Linux / macOS
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. Install the packages + load dataset (details: [DATASET_SETUP.md](DATASET_SETUP.md))
   ```bash
   uv sync                
   uv run python scripts/setup_mvtec_ad.py
   ```
3. Download PatchCore model + weights
   ```bash
   uv sync --extra dl     # install torch++ (take a moment)
   uv run python scripts/download_backbone.py
   ```
4. Run the experiment: `uv run python run.py` (it asks: classical or classical + deep learning, then which categories)

## Selected texture settings

The runner's `specific` step uses the Validation-selected presets in
[`src/methods/texture_presets.py`](src/methods/texture_presets.py): Wood uses
Symlet 4 at depth 5 with scale weights; Leather uses Haar at depth 4 with a
3x3 energy window and scale weights; Tile uses a 29x29 local window without
illumination flattening. Direct `Method()`, `Wavelet()` and `Tile()` calls keep
their earlier defaults. To use the selected settings outside the runner:

```python
from src.methods.texture_presets import build_texture_method

model = build_texture_method("wood").fit(good_train_images)
anomaly_map = model.score(image)
```

The latest runner also keeps the team's `augmentation` step. Leather and Tile
use the same selected model parameters in `specific` and `augmentation`; the
latter adds copies to good Train only. Validation and Test images stay unchanged.
The published 168-configuration results describe the unaugmented `specific`
models, not the new augmentation combinations.

The search compared 168 configurations using mean(Image AUROC, Pixel AUROC)
on Validation, then froze all settings before evaluating Test. Results are
recorded in [`experiments/wavelet_tile_tuning/summary.json`](experiments/wavelet_tile_tuning/summary.json)
and [`validation_trials.csv`](experiments/wavelet_tile_tuning/validation_trials.csv).
The experiment stages are `uv run python -m scripts.tune_wavelet_tile search`,
then `test`, then `report`; outputs go to `results/tuning_wavelet_tile/`.
Search refuses to tune further after that run's Test results have been saved.
