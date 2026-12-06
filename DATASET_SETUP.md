# MVTec AD dataset setup

## Set up the dataset locally

From the repository root, use Python 3.12 or later and make sure `curl` is available.
The [setup script](scripts/setup_mvtec_ad.py) downloads the official MVTec AD archives and extracts them into `data/mvtec_ad/`.

```bash
# All eight categories, starting with Tier 1
python scripts/setup_mvtec_ad.py

# Only Tier 1 (Grid, Wood, Bottle, Transistor)
python scripts/setup_mvtec_ad.py --tier 1

# Only the categories you need
python scripts/setup_mvtec_ad.py --categories bottle transistor
```

The script checks the extracted images and masks against the shared split and skips categories that are already complete.
Downloaded archives are cached in `data/mvtec_ad_archives/`. Git ignores `data/`, so each teammate keeps their own local copy.

## Use the shared Train, Val, and Test split

Read the split from [splits/mvtec_ad_seed42.json](splits/mvtec_ad_seed42.json). It records the team's fixed seed-42 split for all eight categories.
Select `categories[category][split]` using `train`, `val`, or `test`. Resolve `image` and `mask` paths relative to `dataset_root`.
For example, this prints the paths and labels of the first three Bottle validation images when run from the repository root.

```python
import json
from pathlib import Path

manifest = json.loads(Path("splits/mvtec_ad_seed42.json").read_text(encoding="utf-8"))
dataset_root = Path(manifest["dataset_root"])
samples = manifest["categories"]["bottle"]["val"]

for sample in samples[:3]:
    image_path = dataset_root / sample["image"]
    mask_path = dataset_root / sample["mask"] if sample["mask"] else None
    print(image_path, mask_path, sample["label"], sample["defect_type"])
```

`label` is `0` for a good image and `1` for a defective image. Good images have `mask: null` in JSON (`None` in Python).
Val and Test images both live in the original MVTec `test/` folder. Use the JSON to select images for each split.
Use Train to build the model, Val to tune the threshold, and Test to report final results.
