"""Load MVTec AD samples from the team's shared split manifest."""

from collections.abc import Iterator
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "splits" / "mvtec_ad_seed42.json"
IMAGE_SIZE = (256, 256)


def _read_png(path: Path, mode: int) -> NDArray[np.uint8]:
    # Reading through Path also supports non-ASCII file paths on Windows.
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(encoded, mode)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def load_split(
    category: str, split: str
) -> Iterator[tuple[NDArray[np.uint8], int, NDArray[np.uint8]]]:
    """Yield (RGB image, label, binary mask) for one category and split.

    Images have shape (256, 256, 3) and masks have shape (256, 256).
    Label 0 is good and has an all-zero mask. Label 1 is defective.
    Both arrays use uint8, with mask values of 0 or 1.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}. Choose train, val, or test.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    categories = manifest["categories"]
    if category not in categories:
        choices = ", ".join(sorted(categories))
        raise ValueError(f"Unknown category {category!r}. Choose from {choices}.")

    root = REPO_ROOT / manifest["dataset_root"]
    for sample in categories[category][split]:
        image = _read_png(root / sample["image"], cv2.IMREAD_COLOR)
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if sample["mask"] is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            mask = _read_png(root / sample["mask"], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype(np.uint8)

        yield image, sample["label"], mask
