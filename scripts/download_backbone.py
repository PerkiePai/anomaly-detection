"""Download the pretrained WideResNet-50 that PatchCore uses (once per machine, about 130 MB).

    uv run python scripts/download_backbone.py

The weights go to the Hugging Face cache (~/.cache/huggingface), the same place
src/methods/patchcore.py loads them from, so PatchCore needs no network afterwards.
Needs the deep learning packages: uv sync --extra dl
"""
from anomalib.models.components.feature_extractors import TimmFeatureExtractor

TimmFeatureExtractor(backbone="wide_resnet50_2", layers=["layer2", "layer3"], pre_trained=True)
print("Backbone downloaded.")
