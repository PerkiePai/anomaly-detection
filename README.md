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