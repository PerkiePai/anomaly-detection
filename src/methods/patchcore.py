"""PatchCore, the deep learning reference (Roth et al. 2022), built on anomalib's PatchcoreModel.

fit:   frozen WideResNet-50 turns each good image into patch features -> memory bank -> 10% coreset
score: distance from each test patch to its nearest bank patch, upsampled to the image size

Shapes for a 256x256 input: layer2 32x32x512 and layer3 16x16x1024 (upsampled to 32x32),
concatenated into 32x32x1536 = 1024 patch vectors per image.
Needs the dl extra (uv sync --extra dl) and the weights from scripts/download_backbone.py.
"""
import os
import warnings

# Weights come from scripts/download_backbone.py, so never contact the Hugging Face Hub here
# (this also removes its "unauthenticated requests" warning).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Library-internal deprecation notices from timm / anomalib; nothing in our code to fix.
warnings.filterwarnings("ignore", message="Importing from", category=FutureWarning)
warnings.filterwarnings("ignore", message="The anomalib.models.components.dinov2", category=FutureWarning)

import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics the backbone was trained with
STD = np.array([0.229, 0.224, 0.225], np.float32)
CORESET = 0.05 # coreset selection (k-center greedy) = fraction of #image x #patches [0..1]


class PatchCore:
    """coreset: fraction of patches kept in the memory bank. k = 1 nearest neighbour."""

    def __init__(self, coreset=CORESET, batch_size=16):
        self.coreset, self.batch_size = coreset, batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = PatchcoreModel(layers=["layer2", "layer3"], backbone="wide_resnet50_2", pre_trained=True).to(self.device)

    def _tensor(self, imgs):
        """RGB uint8 (H, W, 3) images -> normalised float tensor (N, 3, H, W)."""
        x = (np.stack(imgs).astype(np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)

    def fit(self, good_imgs):
        """Fill the memory bank with patch features of the good Train images."""
        good_imgs = list(good_imgs)
        self.model.train()  # in train mode the model stores embeddings instead of scoring
        for i in range(0, len(good_imgs), self.batch_size):
            self.model(self._tensor(good_imgs[i : i + self.batch_size]))
        self.model.subsample_embedding(self.coreset)
        self.model.eval()
        return self

    def score(self, img):
        """Anomaly map (256x256 float32): nearest-neighbour patch distance, smoothed by anomalib (sigma 4)."""
        with torch.no_grad():
            out = self.model(self._tensor([img]))
        return out.anomaly_map[0].squeeze().cpu().numpy().astype(np.float32)
