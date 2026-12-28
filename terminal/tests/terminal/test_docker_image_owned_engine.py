"""The CUDA 12.5 source image does not acquire replacement engines."""
import os
from pathlib import Path
import unittest
from unittest import mock

from strata_control import acquisition, engine_component, shape_engine, updater


class ImageEnginePolicy(unittest.TestCase):
    def test_updater_refuses_downloads_even_in_explicit_install(self):
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "1", "STRATA_NO_ACQUIRE": "0"}):
            self.assertFalse(acquisition.is_forbidden())
            with self.assertRaisesRegex(updater.UpdateError, "Rebuild the CUDA 12.5.0 image"):
                updater.require_acquisition("engine")
            with self.assertRaisesRegex(updater.UpdateError, "Rebuild"):
                updater.install_engine_file(None, Path("other-engine.tar.gz"))

    def test_shape_uses_local_engine_without_reading_feed(self):
        exe = Path("local-engine")
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "1"}), \
             mock.patch.object(shape_engine, "find", return_value=mock.Mock(exe=exe)), \
             mock.patch.object(updater, "detect_hardware", side_effect=AssertionError("not a prerequisite for the local lookup")), \
             mock.patch.object(updater, "open_feed", side_effect=AssertionError("no update feed")):
            self.assertEqual(shape_engine.ensure("hy4", "https://example.invalid"), exe)

    def test_shape_missing_fails_without_fallback(self):
        notices = []
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "1"}), \
             mock.patch.object(shape_engine, "find", side_effect=engine_component.EngineMissing("missing")), \
             mock.patch.object(updater, "open_feed", side_effect=AssertionError("no update feed")):
            self.assertIsNone(shape_engine.ensure("hy4", "https://example.invalid", emit=notices.append))
        self.assertIn("rebuild the image", notices[0])

    def test_regular_install_policy_is_unchanged(self):
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "0", "STRATA_NO_ACQUIRE": "0"}):
            updater.require_acquisition("engine")

    def test_explicit_shape_refresh_preserves_result_contract_without_feed(self):
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "1"}), \
             mock.patch.object(shape_engine, "find", return_value=mock.Mock(version="0.1.96")), \
             mock.patch.object(updater, "open_feed", side_effect=AssertionError("no update feed")):
            result = shape_engine.refresh("hy4", "https://example.invalid")
            self.assertTrue(result["ok"])
            self.assertFalse(result["changed"])
            self.assertEqual(result["version"], "0.1.96")
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_IMAGE_ONLY": "1"}), \
             mock.patch.object(shape_engine, "find", side_effect=engine_component.EngineMissing("missing")), \
             mock.patch.object(updater, "open_feed", side_effect=AssertionError("no update feed")):
            result = shape_engine.refresh("hy4", "https://example.invalid")
            self.assertFalse(result["ok"])
            self.assertIn("rebuild the image", result["note"])
