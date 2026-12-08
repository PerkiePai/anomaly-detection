"""Guard against using the held-out Test split while selecting texture settings."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import tune_wavelet_tile as tuning


class SplitIsolationTests(unittest.TestCase):
    def test_search_only_requests_validation_and_freezes_all_winners(self):
        requested = []

        def load(category, split):
            requested.append((category, split))
            if split != "val":
                raise AssertionError("Search must not load Test")
            return [(None, 0, None), (None, 1, None)]

        def configs(category):
            p = tuning.INCUMBENT[category]
            return [{"id": tuning.config_id(category, p), "category": category,
                     "origin": "incumbent_control", "params": p}]

        def trial(config, train, validation):
            return {**config, "status": "ok", "image_auroc": 0.8,
                    "pixel_auroc": 0.9, "balanced_auroc": 0.85, "val_f1": 0.8,
                    "val_threshold": 1.0, "fit_seconds": 0.0, "score_ms": 0.0}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(tuning, "OUT", output), \
                    patch.object(tuning, "protocol", return_value={"guard_test": True}), \
                    patch.object(tuning, "train_samples", return_value=[None]), \
                    patch.object(tuning, "load_split", side_effect=load), \
                    patch.object(tuning, "initial_configs", side_effect=configs), \
                    patch.object(tuning, "refinements", return_value=[]), \
                    patch.object(tuning, "run_trial", side_effect=trial), \
                    patch("builtins.print"):
                tuning.search()
            saved = json.loads((output / "selection.json").read_text("utf-8"))
        self.assertFalse(saved["test_used_for_selection"])
        self.assertEqual(set(saved["categories"]), set(tuning.CATEGORIES))
        self.assertEqual(requested, [(category, "val") for category in tuning.CATEGORIES])

    def test_search_refuses_to_retune_after_test_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "test_results.json").write_text("{}", encoding="utf-8")
            with patch.object(tuning, "OUT", output), patch.object(tuning, "load_split") as loader:
                with self.assertRaisesRegex(RuntimeError, "do not retune"):
                    tuning.search()
                loader.assert_not_called()

    def test_search_stays_locked_if_test_was_interrupted(self):
        for filename in ("test_started.json", "test_results.partial.json"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                (output / filename).write_text("{}", encoding="utf-8")
                with patch.object(tuning, "OUT", output), patch.object(tuning, "load_split") as loader:
                    with self.assertRaisesRegex(RuntimeError, "do not retune"):
                        tuning.search()
                    loader.assert_not_called()

    def test_test_resume_keeps_selection_and_skips_completed_models(self):
        class FakeModel:
            def fit(self, images):
                return self

            def score(self, image):
                return np.zeros((8, 8), dtype=np.float32)

        candidate = {"params": {}, "val_threshold": 1.0}
        frozen = {"protocol": {}, "categories": {"wood": {"incumbent": candidate, "winner": candidate}}}
        samples = [(None, label, np.full((8, 8), label, dtype=np.uint8)) for label in (0, 1)]
        metrics = {"image_auroc": 0.8, "pixel_auroc": 0.9, "f1": 0.8, "threshold": 1.0}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            tuning.write_json(output / "selection.json", frozen)
            with patch.object(tuning, "OUT", output), patch.object(tuning, "CATEGORIES", ("wood",)), \
                    patch.object(tuning, "protocol", return_value={}), \
                    patch.object(tuning, "train_samples", return_value=[None]), \
                    patch.object(tuning, "load_split", return_value=samples), \
                    patch.object(tuning, "evaluate", return_value=metrics), patch("builtins.print"):
                with patch.object(tuning, "model_for", side_effect=[FakeModel(), RuntimeError("interrupted")]):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        tuning.final_test()
                self.assertTrue((output / "test_started.json").exists())
                partial = json.loads((output / "test_results.partial.json").read_text("utf-8"))
                self.assertEqual(set(partial["categories"]["wood"]), {"incumbent"})
                with patch.object(tuning, "model_for", return_value=FakeModel()) as factory:
                    tuning.final_test()
                    self.assertEqual(factory.call_count, 1)
                saved = json.loads((output / "test_results.json").read_text("utf-8"))
                self.assertEqual(set(saved["categories"]["wood"]), {"incumbent", "winner"})

    def test_saved_test_results_reject_changed_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            tuning.write_json(output / "selection.json", {"protocol": {}})
            tuning.write_json(output / "test_results.json", {"selection_sha256": "different"})
            with patch.object(tuning, "OUT", output), patch.object(tuning, "load_split") as loader:
                with self.assertRaisesRegex(RuntimeError, "Selection changed"):
                    tuning.final_test()
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
