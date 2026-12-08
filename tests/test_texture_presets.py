"""The runner must use exactly the settings frozen before held-out Test."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run
from src.methods.texture_presets import build_texture_method, get_texture_params
from src.methods.tile import Method as TileMethod
from src.methods.wavelet import Method as WaveletMethod


class SelectedPresetTests(unittest.TestCase):
    def test_presets_match_the_recorded_validation_selection(self):
        path = Path(__file__).resolve().parents[1] / "experiments/wavelet_tile_tuning/summary.json"
        saved = json.loads(path.read_text(encoding="utf-8"))["selection"]
        self.assertFalse(saved["test_used_for_selection"])
        for category in ("wood", "leather", "tile"):
            expected = saved["categories"][category]["winner"]["params"]
            actual = json.loads(json.dumps(get_texture_params(category)))
            self.assertEqual(actual, expected)

    def test_runner_and_factory_reproduce_explicit_model_scores(self):
        rng = np.random.default_rng(42)
        images = [rng.normal(0.5, 0.03, (256, 256)).astype(np.float32) for _ in range(2)]
        probe = images[0].copy()
        probe[80:120, 100:140] += 0.2
        for category in ("wood", "leather", "tile"):
            with self.subTest(category=category):
                params = get_texture_params(category)
                explicit = (TileMethod(**params) if category == "tile"
                            else WaveletMethod(category=category, **params))
                expected = explicit.fit(images).score(probe)
                runner_map = run.build("specific", category).fit(images).score(probe)
                factory_map = build_texture_method(category).fit(images).score(probe)
                np.testing.assert_array_equal(runner_map, expected)
                np.testing.assert_array_equal(factory_map, expected)

    def test_augmented_texture_steps_keep_selected_parameters(self):
        for category in ("leather", "tile"):
            with self.subTest(category=category):
                expected = get_texture_params(category)
                if category == "leather":
                    expected["category"] = category
                self.assertEqual(run.STEPS["specific"](category)[2], expected)
                self.assertEqual(run.STEPS["augmentation"](category)[2], expected)
                self.assertIsInstance(run.build("augmentation", category), type(run.build("specific", category)))
        self.assertIsNone(run.build("augmentation", "wood"))
        self.assertFalse(run.build("specific", "transistor").augment_brightness)
        self.assertTrue(run.build("augmentation", "transistor").augment_brightness_and_blur)

    def test_runner_augments_train_only_and_saves_evaluated_maps(self):
        class RecordingMethod:
            evaluation_options = {"top_k": 2}

            def fit(self, images):
                self.fitted = list(images)
                return self

            def score(self, image):
                self.scored.append(image)
                return np.full((256, 256), float(image.mean()) / 255, dtype=np.float32)

            def __init__(self):
                self.scored = []

        good = np.full((256, 256, 3), 20, dtype=np.uint8)
        defect = np.full_like(good, 180)
        copied = np.full_like(good, 40)
        mask = np.ones((256, 256), dtype=np.uint8)
        samples = [(good, 0, np.zeros_like(mask)), (defect, 1, mask)]
        train = [good]
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "RESULTS", Path(directory)):
            for step, expected_count in (("specific", 1), ("augmentation", 2)):
                with self.subTest(step=step):
                    model = RecordingMethod()
                    with patch.object(run, "build", return_value=model), \
                            patch.dict(run.TRAIN_AUGMENTATIONS, {"tile": lambda images: [copied]}):
                        result = run.run_one(step, "tile", (train, samples, samples))
                    self.assertEqual(len(model.fitted), expected_count)
                    self.assertEqual(len(train), 1)
                    self.assertEqual([id(image) for image in model.scored], [id(good), id(defect)] * 2)
                    self.assertEqual(result["f1"], 1.0)
                    folder = Path(directory) / step / "tile"
                    self.assertEqual(json.loads((folder / "metrics.json").read_text())["f1"], 1.0)
                    with np.load(folder / "maps.npz") as saved:
                        np.testing.assert_array_equal(saved["val_labels"], (0, 1))
                        np.testing.assert_array_equal(saved["test_labels"], (0, 1))
                        self.assertEqual(saved["test_maps"].shape, (2, 256, 256))


if __name__ == "__main__":
    unittest.main()
