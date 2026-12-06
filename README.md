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
2. Install the packages (uv also downloads Python 3.12 if you don't have it)
   ```bash
   uv sync                
   uv sync --extra dl     # [OPTIONAL] required for PatchCore
   ```
3. Download the dataset (details: [DATASET_SETUP.md](DATASET_SETUP.md))
   ```bash
   uv run python scripts/setup_mvtec_ad.py --tier 1
   ```
4. Run the experiment: `uv run python run.py` (it asks: classical or classical + deep learning, then which categories)