import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

numpy_stub = types.ModuleType("numpy")
numpy_stub.asarray = lambda *args, **kwargs: None
numpy_stub.int16 = object()
sounddevice_stub = types.ModuleType("sounddevice")
openwakeword_stub = types.ModuleType("openwakeword")
openwakeword_model_stub = types.ModuleType("openwakeword.model")
openwakeword_model_stub.Model = object

sys.modules.setdefault("numpy", numpy_stub)
sys.modules.setdefault("sounddevice", sounddevice_stub)
sys.modules.setdefault("openwakeword", openwakeword_stub)
sys.modules.setdefault("openwakeword.model", openwakeword_model_stub)

import wake


class WakeResourceTests(unittest.TestCase):
    def test_missing_melspectrogram_reports_repair_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory)
            resources = package_dir / "resources" / "models"
            resources.mkdir(parents=True)

            with patch.object(
                wake,
                "find_openwakeword_package",
                return_value=package_dir,
            ):
                result = wake.check_wakeword_resources()

        self.assertFalse(result["ok"])
        self.assertIn("melspectrogram.onnx", result["message"])
        self.assertIn("download_models", result["message"])
        self.assertIn("pip install -U openwakeword", result["message"])

    def test_complete_resources_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory)
            resources = package_dir / "resources" / "models"
            resources.mkdir(parents=True)
            for name in wake.REQUIRED_RESOURCE_FILES:
                (resources / name).write_bytes(b"")

            with patch.object(
                wake,
                "find_openwakeword_package",
                return_value=package_dir,
            ):
                result = wake.check_wakeword_resources()

        self.assertTrue(result["ok"])
        self.assertEqual(result["missing"], [])

    def test_custom_wake_model_missing_fails_before_resource_init(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "wake.onnx"
            model.write_bytes(b"")
            with patch.object(
                wake,
                "check_wakeword_resources",
                return_value={
                    "ok": False,
                    "missing": ["melspectrogram.onnx"],
                    "resources_dir": Path("/tmp/resources"),
                    "message": "OpenWakeWord 必要資源缺失",
                },
            ):
                with self.assertRaises(wake.WakeWordResourceError):
                    wake.WakeWordDetector(model_path=model)


if __name__ == "__main__":
    unittest.main()
