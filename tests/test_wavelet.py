"""Deterministic synthetic checks, not MVTec performance measurements."""
import unittest

import numpy as np
import pywt

from src.methods.wavelet import Method, Wavelet, for_category
from src.preprocess import clahe, flatten_illumination


class WoodTests(unittest.TestCase):
    @staticmethod
    def texture(axis=1, phase=0, seed=17):
        rng = np.random.default_rng(seed)
        coords = np.indices((256, 256))[axis]
        return (0.5 + 0.12 * np.sin(2 * np.pi * coords / 16 + phase)
                + rng.normal(0, 0.003, (256, 256))).astype(np.float32)

    def assert_map(self, result):
        self.assertEqual(result.shape, (256, 256))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), 0)

    def test_both_grain_directions_and_local_defects(self):
        learned = []
        for axis in (0, 1):
            good = [self.texture(axis, phase=i * 0.7, seed=17 + i) for i in range(4)]
            model = for_category("wood", level=2).fit(good)
            learned.append(model.grain_bands_)
            self.assertIsInstance(model, Method)
            self.assertEqual(model.training_count_, 4)
            self.assertEqual(model.energy_mean_.shape, (2, 3))
            self.assertTrue(np.isfinite(model.energy_std_).all())
            normal = self.texture(axis, seed=31)
            defect = normal.copy()
            defect[95:143, 99:147] = 0.95
            result, normal_map = model.score(defect), model.score(normal)
            self.assert_map(result)
            self.assertGreater(float(result[95:143, 99:147].mean()),
                               float(normal_map[95:143, 99:147].mean()) + 1e-4)
            self.assertGreater(float(result[95:143, 99:147].mean()),
                               float(result[31:79, 35:83].mean()) + 1e-4)
        self.assertEqual(learned[0], ("h", "h"))
        self.assertEqual(learned[1], ("v", "v"))

    def test_inconsistent_grain_keeps_all_detail_bands(self):
        good = [self.texture(axis) for axis in (0, 1)]
        self.assertEqual(Method().fit(good).grain_bands_, (None, None))

    def test_haar_and_db4_reconstruction_dimensions(self):
        img = self.texture()
        for wavelet in ("haar", "db4"):
            for level in (1, 2, 3, 4):
                with self.subTest(wavelet=wavelet, level=level):
                    model = Method(wavelet=wavelet, level=level).fit([img])
                    self.assert_map(model.score(img))

    def test_rgb_uint8_float_and_shared_preprocessing(self):
        rgb = np.repeat((self.texture() * 255).astype(np.uint8)[..., None], 3, axis=2)
        equivalent = rgb.astype(np.float32) / 255
        int_model = Method().fit([rgb])
        float_model = Method().fit([equivalent])
        # OpenCV rounds uint8 grayscale before scaling, while float RGB stays float.
        np.testing.assert_allclose(int_model.score(rgb), float_model.score(equivalent), atol=2e-7)
        for image in (flatten_illumination(rgb), clahe(rgb)):
            self.assert_map(Method().fit([image]).score(image))
        signed = flatten_illumination(rgb) - 0.5
        self.assertLess(float(signed.min()), 0)
        self.assert_map(Method().fit([signed]).score(signed))

    def test_determinism_generators_and_no_input_mutation(self):
        good = [self.texture(phase=i * 0.7) for i in range(3)]
        originals = [img.copy() for img in good]
        model = Method()
        self.assertIs(model.fit(iter(good)), model)
        probe = self.texture(seed=31)
        original_probe = probe.copy()
        np.testing.assert_array_equal(model.score(probe), model.score(probe))
        np.testing.assert_array_equal(Method().fit(good).score(probe), model.score(probe))
        for img, original in zip(good, originals):
            np.testing.assert_array_equal(img, original)
        np.testing.assert_array_equal(probe, original_probe)

    def test_constant_normal_and_score_scale(self):
        normal = np.full((256, 256), 0.5, dtype=np.float32)
        model = Method().fit([normal])
        np.testing.assert_array_equal(model.score(normal), np.zeros_like(normal))
        mild, strong = normal.copy(), normal.copy()
        mild[95:143, 99:147] = 0.65
        strong[95:143, 99:147] = 0.95
        self.assertGreater(float(model.score(strong).max()), 2 * float(model.score(mild).max()))

    def test_empty_training_and_score_before_fit(self):
        img = self.texture()
        model = Method()
        with self.assertRaises(RuntimeError):
            model.score(img)
        for empty in ([], iter(()), np.empty((0, 256, 256))):
            with self.assertRaises(ValueError):
                model.fit(empty)
        model.fit([img])
        with self.assertRaises(ValueError):
            model.fit([])
        with self.assertRaises(RuntimeError):
            model.score(img)

    def test_invalid_images_and_configuration(self):
        model = Method().fit([self.texture()])
        for invalid in (None, np.zeros((128, 256)), np.zeros((256, 256, 4)),
                        np.full((256, 256), np.nan), np.full((256, 256), np.inf),
                        np.zeros((256, 256), dtype=np.complex64)):
            with self.subTest(invalid=getattr(invalid, "shape", None)), self.assertRaises(ValueError):
                model.score(invalid)
        for params in ({"level": 0}, {"level": 99}, {"level": True}, {"energy_window": 2},
                       {"eps": 0}, {"dominance_ratio": 1}, {"wavelet": "invalid"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                Method(**params)
        with self.assertRaises(ValueError):
            for_category("tile")


class LeatherTests(unittest.TestCase):
    @staticmethod
    def texture(seed=17):
        return np.random.default_rng(seed).normal(0.5, 0.035, (256, 256)).astype(np.float32)

    def test_random_texture_and_both_energy_deviations(self):
        good = [self.texture(seed=i) for i in range(6)]
        copies = [img.copy() for img in good]
        model = for_category("leather").fit(iter(good))
        self.assertEqual(model.grain_bands_, (None, None))
        probe = self.texture(seed=31)
        normal = model.score(probe)
        for rough in (False, True):
            with self.subTest(rough=rough):
                defect = probe.copy()
                defect[80:144, 96:160] = (np.random.default_rng(41).normal(0.5, 0.15, (64, 64))
                                         if rough else 0.5)
                original = defect.copy()
                result = model.score(defect)
                self.assertEqual(result.shape, (256, 256))
                self.assertEqual(result.dtype, np.float32)
                self.assertTrue(np.isfinite(result).all())
                self.assertGreaterEqual(float(result.min()), 0)
                self.assertGreater(float(result[88:136, 104:152].mean()),
                                   float(normal[88:136, 104:152].mean()))
                self.assertGreater(float(result[88:136, 104:152].mean()),
                                   float(result[16:64, 16:64].mean()))
                np.testing.assert_array_equal(result, model.score(defect))
                np.testing.assert_array_equal(defect, original)
        for image, original in zip(good, copies):
            np.testing.assert_array_equal(image, original)

    def test_directional_training_does_not_drop_leather_bands(self):
        good = [WoodTests.texture(phase=i) for i in range(3)]
        model = for_category("leather").fit(good)
        self.assertEqual(model.grain_bands_, (None, None))

    def test_constant_training_and_both_bases(self):
        img = np.full((256, 256), 0.5, dtype=np.float32)
        for wavelet in ("haar", "db4"):
            with self.subTest(wavelet=wavelet):
                model = for_category("leather", wavelet=wavelet).fit([img])
                result = model.score(img)
                self.assertEqual(result.shape, (256, 256))
                self.assertEqual(result.dtype, np.float32)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result, 0, atol=1e-6)
                defect = img.copy()
                defect[95:143, 99:147] = 0.95
                self.assertGreater(float(model.score(defect)[95:143, 99:147].mean()),
                                   float(result[95:143, 99:147].mean()))

    def test_shared_preprocessed_format_and_fitting_errors(self):
        gray = flatten_illumination(self.texture()) - 0.5
        model = for_category("leather")
        with self.assertRaises(RuntimeError):
            model.score(gray)
        with self.assertRaises(ValueError):
            model.fit([])
        model.fit([gray])
        result = model.score(gray)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result, model.score(gray))


class CandidateWaveletTests(unittest.TestCase):
    def test_named_class_matches_factory_and_preserves_legacy_baseline(self):
        good = [WoodTests.texture(seed=i) for i in range(3)]
        probe = WoodTests.texture(seed=41)
        for category, depth in (("wood", 4), ("leather", 2)):
            direct = Wavelet(category=category).fit(good)
            factory = for_category(category).fit(good)
            self.assertIsInstance(factory, Wavelet)
            self.assertIsInstance(factory, Method)
            self.assertEqual(direct.category, category)
            self.assertEqual(direct.level, depth)
            np.testing.assert_array_equal(direct.score(probe), factory.score(probe))
        original = Method().fit(good)
        np.testing.assert_array_equal(Wavelet(level=2).fit(good).score(probe), original.score(probe))

    def test_selected_factory_and_original_baseline_are_explicit(self):
        self.assertEqual(for_category("wood").level, 4)
        self.assertEqual(for_category("wood", level=2).level, 2)
        self.assertEqual(Method().level, 2)
        self.assertEqual(for_category("leather").energy_window, 5)
        self.assertEqual(for_category("wood").variant, "baseline")
        for axis, band in ((0, "h"), (1, "v")):
            image = WoodTests.texture(axis)
            model = for_category("wood").fit([image])
            self.assertEqual(model.grain_bands_, (band,) * 4)
            WoodTests.assert_map(self, model.score(image))

    def test_parallel_and_perpendicular_scratches_in_both_directions(self):
        for axis in (0, 1):
            good = [WoodTests.texture(axis, phase=i * 0.7, seed=i) for i in range(5)]
            baseline = Method().fit(good)
            model = Method(variant="robust", padding=16).fit(good)
            normal = WoodTests.texture(axis, seed=41)
            for parallel in (True, False):
                mask = np.zeros((256, 256), bool)
                line_axis = axis if parallel else 1 - axis
                if line_axis == 0:
                    mask[105:108, :] = True
                else:
                    mask[:, 105:108] = True
                defect = normal.copy()
                defect[mask] += 0.4
                result = model.score(defect)
                WoodTests.assert_map(self, result)
                self.assertGreater(float(result[mask].mean()), float(model.score(normal)[mask].mean()) + 0.01)
                if parallel:
                    # A full-length scratch occupies precisely the suppressed band.
                    self.assertGreater(float(result[mask].mean()), float(baseline.score(defect)[mask].mean()) + 0.01)

    def test_haar_db4_perfect_reconstruction_and_padding_crop(self):
        image = WoodTests.texture()
        for wavelet in ("haar", "db4"):
            for padding in (0, 16):
                model = Method(wavelet=wavelet, padding=padding, variant="robust").fit([image])
                coefficients = model._decompose(image)
                recovered = pywt.waverec2(coefficients, wavelet, mode="symmetric")
                np.testing.assert_allclose(model._crop(recovered), image, atol=1e-6)
                corner = image.copy()
                corner[:8, :8] += 0.4
                WoodTests.assert_map(self, model.score(corner))
                self.assertGreater(float(model.score(corner)[:8, :8].mean()),
                                   float(model.score(image)[:8, :8].mean()))

    def test_baseline_reproduces_original_score_formulas(self):
        image = WoodTests.texture(seed=41)
        for category in ("wood", "leather"):
            model = Method(category=category).fit([WoodTests.texture(seed=i) for i in range(3)])
            coefficients = pywt.wavedec2(image, "haar", mode="symmetric", level=2)
            if category == "wood":
                kept = [np.zeros_like(coefficients[0])]
                for grain, details in zip(model.grain_bands_, coefficients[1:]):
                    kept.append(tuple(np.zeros_like(c) if band == grain else c
                                      for band, c in zip(("h", "v", "d"), details)))
                expected = np.abs(pywt.waverec2(kept, "haar", mode="symmetric")).astype(np.float32)
            else:
                import cv2
                expected = np.zeros((256, 256), dtype=np.float64)
                for scale, details in enumerate(coefficients[1:]):
                    for band, detail in enumerate(details):
                        energy = cv2.blur(detail.astype(np.float64) ** 2, (5, 5))
                        deviation = np.abs(energy - model.energy_mean_[scale, band])
                        deviation /= max(model.energy_std_[scale, band], 1e-6)
                        expected += cv2.resize(deviation, (256, 256), interpolation=cv2.INTER_LINEAR)
                expected = (expected / 6).astype(np.float32)
            np.testing.assert_array_equal(model.score(image), expected)

    def test_robust_calibration_resists_one_high_energy_training_image(self):
        good = [LeatherTests.texture(seed=i) for i in range(8)]
        clean = Method(category="leather", variant="robust").fit(good)
        outlier = np.random.default_rng(99).normal(0.5, 0.3, (256, 256)).astype(np.float32)
        contaminated = Method(category="leather", variant="robust").fit(good + [outlier])
        np.testing.assert_allclose(clean.energy_center_, contaminated.energy_center_, atol=0.15)
        self.assertGreater(float(contaminated.energy_mean_.mean()), 4 * float(clean.energy_mean_.mean()))

    def test_robust_leather_rough_and_smooth_patches(self):
        good = [LeatherTests.texture(seed=i) for i in range(5)]
        model = Method(category="leather", variant="robust", padding=16).fit(iter(good))
        normal = LeatherTests.texture(seed=41)
        for amplitude in (0.0, 0.15):
            image = normal.copy()
            image[80:144, 96:160] = np.random.default_rng(99).normal(0.5, amplitude, (64, 64))
            result = model.score(image)
            WoodTests.assert_map(self, result)
            self.assertGreater(float(result[88:136, 104:152].mean()),
                               float(model.score(normal)[88:136, 104:152].mean()) + 1)
        self.assertEqual(model.grain_bands_, (None, None))

    def test_candidate_determinism_no_mutation_and_fixed_score_scale(self):
        good = [WoodTests.texture(seed=i) for i in range(3)]
        copies = [image.copy() for image in good]
        model = Method(variant="robust", padding=16).fit(iter(good))
        image = WoodTests.texture(seed=41)
        original = image.copy()
        expected = model.score(image)
        np.testing.assert_array_equal(expected, model.score(image))
        np.testing.assert_array_equal(expected, Method(variant="robust", padding=16).fit(good).score(image))
        for current, saved in zip(good + [image], copies + [original]):
            np.testing.assert_array_equal(current, saved)
        normal = np.full((256, 256), 0.5, np.float32)
        model.fit([normal])
        mild, strong = normal.copy(), normal.copy()
        mild[:, 105:108] += 0.1
        strong[:, 105:108] += 0.3
        self.assertGreater(float(model.score(strong).max()), 2 * float(model.score(mild).max()))

    def test_candidate_configuration_and_failed_refit(self):
        for params in ({"variant": "unknown"}, {"padding": 3}, {"padding": True},
                       {"grain_weight": -0.1}, {"grain_consistency": 0}, {"grain_z": -1},
                       {"robust_floor": 0}, {"scale_weights": (0, 0)}, {"scale_weights": (1,)}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                Method(**params)
        model = Method(variant="robust").fit([WoodTests.texture()])
        with self.assertRaises(ValueError):
            model.fit([np.full((256, 256), np.nan)])
        with self.assertRaises(RuntimeError):
            model.score(WoodTests.texture())
        self.assertEqual(model.training_count_, 0)

    def test_large_finite_inputs_and_scale_selection(self):
        image = WoodTests.texture() * np.float32(1e38)
        for category in ("wood", "leather"):
            for variant in ("baseline", "robust"):
                model = Method(category=category, variant=variant).fit([image])
                WoodTests.assert_map(self, model.score(image))
        image = WoodTests.texture()
        model = Method(scale_weights=(1, 0)).fit([image])
        coefficients = model._decompose(image)
        details = [np.zeros_like(coefficients[0])]
        details.append(tuple(np.zeros_like(c) if name == model.grain_bands_[0] else c
                             for name, c in zip(("h", "v", "d"), coefficients[1])))
        details.append(tuple(np.zeros_like(c) for c in coefficients[2]))
        expected = np.abs(pywt.waverec2(details, "haar", mode="symmetric"))
        np.testing.assert_allclose(model.score(image), expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
