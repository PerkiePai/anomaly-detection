"""Synthetic Tile checks only; no MVTec tuning or evaluation."""
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from src.methods.tile import Method, Tile, for_category
from src.preprocess import clahe, flatten_illumination


class TileTests(unittest.TestCase):
    @staticmethod
    def texture(seed=17):
        return np.random.default_rng(seed).normal(0.5, 0.012, (256, 256)).astype(np.float32)

    def assert_map(self, result):
        self.assertEqual(result.shape, (256, 256))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), 0)

    def test_uniform_surface_and_bright_dark_defects(self):
        normal = np.full((256, 256), 0.5, dtype=np.float32)
        model = for_category("tile").fit([normal])
        self.assertIsInstance(model, Method)
        np.testing.assert_allclose(model.score(normal), 0, atol=1e-5)
        for value in (0.2, 0.8):
            with self.subTest(value=value):
                defect = normal.copy()
                defect[80:128, 90:138] = value
                result = model.score(defect)
                self.assert_map(result)
                self.assertGreater(float(result[80:128, 90:138].mean()),
                                   float(result[16:64, 16:64].mean()) + 1)

    def test_speckled_training_and_bright_dark_defects(self):
        good = [self.texture(i) for i in range(4)]
        model = Method().fit(good)
        normal = self.texture(31)
        normal_map = model.score(normal)
        for value in (0.15, 0.85):
            with self.subTest(value=value):
                defect = normal.copy()
                defect[80:128, 90:138] = value
                result = model.score(defect)
                self.assert_map(result)
                self.assertGreater(float(result[80:128, 90:138].mean()),
                                   float(normal_map[80:128, 90:138].mean()) + 1)
                self.assertGreater(float(result[80:128, 90:138].mean()),
                                   float(result[16:64, 16:64].mean()) + 1)

    def test_uneven_illumination_is_suppressed(self):
        good = [self.texture(i) for i in range(3)]
        _, x = np.mgrid[:256, :256]
        uneven = self.texture(31) + (0.3 * (x / 255 - 0.5)).astype(np.float32)
        flattened = Method().fit(good).score(uneven)
        raw = Method(flatten=False).fit(good).score(uneven)
        self.assert_map(flattened)
        self.assertLess(float(flattened[50:206, 50:206].mean()),
                        float(raw[50:206, 50:206].mean()))
        defect = uneven.copy()
        defect[80:128, 90:138] += 0.3
        result = Method().fit(good).score(defect)
        self.assertGreater(float(result[80:128, 90:138].mean()),
                           float(flattened[80:128, 90:138].mean()))

    def test_runner_flattening_is_not_applied_twice(self):
        good = [self.texture(i) for i in range(3)]
        probe = self.texture(31)
        probe[80:128, 90:138] = 0.85
        internal = Method().fit(good).score(probe)
        prepared = [flatten_illumination(img) for img in good]
        prepared_probe = flatten_illumination(probe)
        with patch("src.methods.tile.flatten_illumination", side_effect=AssertionError("double flattening")):
            model = Method(flatten=False).fit(prepared)
            np.testing.assert_allclose(model.score(prepared_probe), internal, atol=1e-6)

    def test_rgb_grayscale_and_shared_float_preprocessing(self):
        gray = (self.texture() * 255).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        gray_model, rgb_model = Method().fit([gray]), Method().fit([rgb])
        np.testing.assert_allclose(gray_model.score(gray), rgb_model.score(rgb), atol=1e-6)
        for prepared in (clahe(rgb), flatten_illumination(rgb) - 0.5):
            self.assert_map(Method(flatten=False).fit([prepared]).score(prepared))
        float_model = Method().fit([rgb.astype(np.float32) / 255])
        self.assert_map(float_model.score(rgb.astype(np.float32) / 255))

    def test_determinism_generators_and_no_input_mutation(self):
        good = [self.texture(i) for i in range(3)]
        copies = [img.copy() for img in good]
        model = Method()
        self.assertIs(model.fit(iter(good)), model)
        self.assertEqual(model.training_count_, len(good))
        probe = self.texture(31)
        original = probe.copy()
        np.testing.assert_array_equal(model.score(probe), model.score(probe))
        np.testing.assert_array_equal(Method().fit(good).score(probe), model.score(probe))
        for image, copy in zip(good, copies):
            np.testing.assert_array_equal(image, copy)
        np.testing.assert_array_equal(probe, original)

    def test_scores_are_not_normalized_per_image(self):
        normal = np.full((256, 256), 0.5, dtype=np.float32)
        model = Method().fit([normal])
        mild, strong = normal.copy(), normal.copy()
        mild[80:128, 90:138] = 0.6
        strong[80:128, 90:138] = 0.8
        self.assertGreater(float(model.score(strong).max()), 2 * float(model.score(mild).max()))

    def test_empty_training_and_score_before_fit(self):
        probe = self.texture()
        model = Method()
        with self.assertRaises(RuntimeError):
            model.score(probe)
        for empty in ([], iter(()), np.empty((0, 256, 256))):
            with self.assertRaises(ValueError):
                model.fit(empty)
        model.fit([probe])
        with self.assertRaises(ValueError):
            model.fit([])
        with self.assertRaises(RuntimeError):
            model.score(probe)

    def test_invalid_images_and_configuration(self):
        model = Method().fit([self.texture()])
        for invalid in (None, np.zeros((0, 0)), np.zeros((256, 256, 4)),
                        np.full((256, 256), np.nan), np.full((256, 256), np.inf),
                        np.zeros((256, 256), dtype=np.complex64)):
            with self.subTest(shape=getattr(invalid, "shape", None)), self.assertRaises(ValueError):
                model.score(invalid)
        for params in ({"sigma": 0}, {"sigma": np.inf}, {"eps": 0}, {"flatten": 1},
                       {"local_window": 2}, {"local_window": True}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                Method(**params)
        with self.assertRaises(ValueError):
            for_category("wood")


class CandidateTileTests(unittest.TestCase):
    def test_named_class_matches_factory_and_preserves_legacy_baseline(self):
        good = [TileTests.texture(i) for i in range(3)]
        probe = TileTests.texture(41)
        direct, factory = Tile().fit(good), for_category("tile").fit(good)
        self.assertIsInstance(factory, Tile)
        self.assertIsInstance(factory, Method)
        self.assertEqual(direct.local_windows, (15,))
        np.testing.assert_array_equal(direct.score(probe), factory.score(probe))
        original = Method().fit(good)
        np.testing.assert_array_equal(Tile(local_window=9).fit(good).score(probe), original.score(probe))

    def test_selected_factory_and_original_baseline_are_explicit(self):
        self.assertEqual(for_category("tile").local_windows, (15,))
        self.assertEqual(for_category("tile", local_window=9).local_windows, (9,))
        self.assertEqual(Method().local_windows, (9,))
        self.assertEqual(for_category("tile").variant, "baseline")

    @staticmethod
    def speckles(seed):
        rng = np.random.default_rng(seed)
        image = rng.normal(0.5, 0.005, (256, 256)).astype(np.float32)
        y, x = rng.integers(16, 240, size=(2, 150))
        image[y, x] += rng.choice((-0.15, 0.15), size=150)
        return image

    def test_small_cracks_bright_dark_defects_and_normal_speckles(self):
        good = [self.speckles(i) for i in range(5)]
        model = Method(variant="robust", local_windows=(3, 9)).fit(good)
        normal = self.speckles(41)
        normal_map = model.score(normal)
        for change in (-0.15, 0.15):
            defect = normal.copy()
            defect[64:192, 127] += change
            result = model.score(defect)
            TileTests.assert_map(self, result)
            self.assertGreater(float(result[72:184, 123:132].mean()),
                               float(normal_map[72:184, 123:132].mean()) + 1)
            spot = normal.copy()
            spot[100:124, 100:124] += change
            self.assertGreater(float(model.score(spot)[100:124, 100:124].mean()),
                               float(normal_map[100:124, 100:124].mean()) + 1)
        # A line has more spatial support than a normal isolated speck of equal contrast.
        plain = np.full((256, 256), 0.5, np.float32)
        speck, crack = plain.copy(), plain.copy()
        speck[128, 127] -= 0.15
        crack[64:192, 127] -= 0.15
        self.assertGreater(float(model.score(crack)[124:133, 123:132].mean()),
                           float(model.score(speck)[124:133, 123:132].mean()))

    def test_selected_factory_retains_small_crack_responses(self):
        good = [self.speckles(i) for i in range(5)]
        model = for_category("tile").fit(good)
        normal = self.speckles(41)
        normal_score = model.score(normal)[72:184, 120:135].mean()
        for contrast in (-0.15, 0.15):
            image = normal.copy()
            image[64:192, 127] += contrast
            result = model.score(image)
            TileTests.assert_map(self, result)
            self.assertGreater(float(result[72:184, 120:135].mean()), float(normal_score) + 1)

    def test_baseline_reproduces_original_features_and_scores(self):
        good = [TileTests.texture(i) for i in range(3)]
        model = Method().fit(good)
        image = TileTests.texture(41)
        gray = flatten_illumination(image).astype(np.float64)
        mean = cv2.blur(gray, (9, 9))
        std = np.sqrt(np.maximum(cv2.blur(gray ** 2, (9, 9)) - mean ** 2, 0))
        expected = np.abs(np.stack((mean, std), axis=-1) - model.feature_mean_)
        expected = (expected / np.maximum(model.feature_std_, 1e-3)).mean(axis=-1).astype(np.float32)
        np.testing.assert_array_equal(expected, model.score(image))

    def test_robust_calibration_and_determinism(self):
        good = [TileTests.texture(i) for i in range(8)]
        originals = [image.copy() for image in good]
        clean = Method(variant="robust", local_windows=(3, 9)).fit(iter(good))
        outlier = np.full((256, 256), 0.9, np.float32)
        contaminated = Method(variant="robust", local_windows=(3, 9)).fit(good + [outlier])
        np.testing.assert_allclose(clean.feature_center_, contaminated.feature_center_, atol=0.002)
        self.assertGreater(float(contaminated.feature_mean_[0] - clean.feature_mean_[0]), 0.04)
        for image, original in zip(good, originals):
            np.testing.assert_array_equal(image, original)
        probe = TileTests.texture(41)
        saved = probe.copy()
        result = clean.score(probe)
        TileTests.assert_map(self, result)
        np.testing.assert_array_equal(result, clean.score(probe))
        np.testing.assert_array_equal(result, Method(variant="robust", local_windows=(3, 9)).fit(good).score(probe))
        np.testing.assert_array_equal(probe, saved)

    def test_candidate_uses_shared_flattening_and_fixed_scale(self):
        normal = np.full((256, 256), 0.5, np.float32)
        internal = Method(variant="robust", local_windows=(3, 9)).fit([normal])
        prepared = flatten_illumination(normal)
        external = Method(variant="robust", local_windows=(3, 9), flatten=False).fit([prepared])
        mild, strong = normal.copy(), normal.copy()
        mild[100:124, 100:124] += 0.1
        strong[100:124, 100:124] += 0.3
        expected = internal.score(strong)
        with patch("src.methods.tile.flatten_illumination", side_effect=AssertionError("double flattening")):
            np.testing.assert_allclose(external.score(flatten_illumination(strong)), expected, atol=1e-6)
        self.assertGreater(float(internal.score(strong).max()), 2 * float(internal.score(mild).max()))

    def test_candidate_configuration_and_failed_refit(self):
        for params in ({"variant": "unknown"}, {"local_windows": ()}, {"local_windows": (2, 9)},
                       {"local_windows": (3, 3)}, {"local_windows": (True, 9)}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                Method(**params)
        model = Method(variant="robust").fit([TileTests.texture()])
        with self.assertRaises(ValueError):
            model.fit([np.full((256, 256), np.nan)])
        with self.assertRaises(RuntimeError):
            model.score(TileTests.texture())
        self.assertEqual(model.training_count_, 0)

    def test_large_finite_inputs(self):
        image = TileTests.texture() * np.float32(1e38)
        for variant in ("baseline", "robust"):
            model = Method(variant=variant, local_windows=(3, 9)).fit([image])
            TileTests.assert_map(self, model.score(image))


if __name__ == "__main__":
    unittest.main()
