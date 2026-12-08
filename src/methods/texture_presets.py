"""Texture presets selected from 168 Train/Validation experiments.

Selection maximizes mean(Image AUROC, Pixel AUROC) on the shared seed-42
Validation split. Test outcomes do not select or modify these parameters.
Full results: experiments/wavelet_tile_tuning/summary.json.
Method(), Wavelet() and Tile() keep their earlier constructor defaults.
The team runner explicitly applies these presets to its specific step.
"""

SELECTED_TEXTURE_PARAMS = {
    "wood": {
        "wavelet": "sym4", "level": 5, "energy_window": 5,
        "dominance_ratio": 2.0, "eps": 1e-6, "variant": "baseline",
        "grain_consistency": 0.75, "grain_weight": 0.05, "grain_z": 3.0,
        "robust_floor": 0.1, "padding": 0,
        "scale_weights": (0.5, 0.625, 0.75, 0.875, 1.0),
    },
    "leather": {
        "wavelet": "haar", "level": 4, "energy_window": 3,
        "dominance_ratio": 2.0, "eps": 1e-6, "variant": "baseline",
        "grain_consistency": 0.75, "grain_weight": 0.05, "grain_z": 3.0,
        "robust_floor": 0.1, "padding": 0,
        "scale_weights": (1.0, 0.8333333333333334, 0.6666666666666667, 0.5),
    },
    "tile": {
        "sigma": 25, "flatten": False, "local_window": 29,
        "eps": 1e-3, "variant": "baseline", "local_windows": None,
    },
}


def get_texture_params(category):
    """Return an independent parameter dictionary for a supported category."""
    if category not in SELECTED_TEXTURE_PARAMS:
        raise ValueError("Texture presets cover wood, leather and tile only")
    # Nested settings are immutable tuples/scalars; constructors copy arrays.
    return SELECTED_TEXTURE_PARAMS[category].copy()


def build_texture_method(category, **overrides):
    """Construct a selected method with optional explicit parameter overrides.

    Changing a wavelet level also requires compatible scale_weights, or
    scale_weights=None to use uniform weights at the new depth.
    """
    params = {**get_texture_params(category), **overrides}
    if category == "tile":
        from .tile import Tile
        return Tile(**params)
    from .wavelet import Wavelet
    return Wavelet(category=category, **params)
