import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
_app = QApplication.instance() or QApplication(sys.argv)

from utils.config import Config


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_file = Path(self.temp_dir.name) / "config.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_default_initialization_when_file_not_found(self):
        cfg = Config(config_path=self.config_file)
        self.assertFalse(self.config_file.exists())
        self.assertEqual(cfg.get("speed_multiplier"), 4.0)
        self.assertEqual(cfg.get("blur_mode"), 1)
        self.assertEqual(cfg.get("blur_plates"), False)

    def test_load_existing_config(self):
        initial_data = {
            "speed_multiplier": 8.0,
            "blur_mode": 2,
            "output_filename": "CustomOutput"
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("speed_multiplier"), 8.0)
        self.assertEqual(cfg.get("blur_mode"), 2)
        self.assertEqual(cfg.get("blur_plates"), False)
        self.assertEqual(cfg.get("output_filename"), "CustomOutput")

    def test_load_existing_config_blur_mode_plate(self):
        initial_data = {
            "blur_mode": 3
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("blur_mode"), 3)
        self.assertEqual(cfg.get("blur_plates"), True)

    def test_load_legacy_blur_plates_setting(self):
        initial_data = {
            "blur_plates": True
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("blur_mode"), 3)
        self.assertEqual(cfg.get("blur_plates"), True)

    def test_set_does_not_save_to_disk_by_default(self):
        initial_data = {
            "input_dir": "/initial/path",
            "speed_multiplier": 4.0
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)

        # Update in-memory values
        cfg.set("input_dir", "/new/path")
        cfg.set("speed_multiplier", 16.0)

        # In-memory values should be updated
        self.assertEqual(cfg.get("input_dir"), "/new/path")
        self.assertEqual(cfg.get("speed_multiplier"), 16.0)

        # File on disk should remain unchanged
        with open(self.config_file, "r") as f:
            disk_data = json.load(f)
        self.assertEqual(disk_data["input_dir"], "/initial/path")
        self.assertEqual(disk_data["speed_multiplier"], 4.0)

    def test_set_with_auto_save_true(self):
        cfg = Config(config_path=self.config_file)
        cfg.set("output_filename", "SavedOutput", auto_save=True)

        self.assertTrue(self.config_file.exists())
        with open(self.config_file, "r") as f:
            disk_data = json.load(f)
        self.assertEqual(disk_data["output_filename"], "SavedOutput")
        self.assertNotIn("blur_plates", disk_data)
        self.assertIn("blur_mode", disk_data)

    def test_explicit_save(self):
        cfg = Config(config_path=self.config_file)
        cfg.set("speed_multiplier", 10.0)
        cfg.set("blur_mode", 2)
        self.assertFalse(self.config_file.exists())

        cfg.save()
        self.assertTrue(self.config_file.exists())
        with open(self.config_file, "r") as f:
            disk_data = json.load(f)
        self.assertEqual(disk_data["speed_multiplier"], 10.0)
        self.assertEqual(disk_data["blur_mode"], 2)
        self.assertNotIn("blur_plates", disk_data)

    def test_default_blur_human_face_setting(self):
        cfg = Config(config_path=self.config_file)
        self.assertFalse(cfg.get("blur_human_face"))

    def test_load_and_save_blur_human_face(self):
        initial_data = {
            "blur_human_face": True
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertTrue(cfg.get("blur_human_face"))

        cfg.set("blur_human_face", False)
        cfg.save()

        with open(self.config_file, "r") as f:
            disk_data = json.load(f)
        self.assertFalse(disk_data["blur_human_face"])

    def test_default_mode_and_service_interval(self):
        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("mode"), "gui")
        self.assertEqual(cfg.get("execution_mode"), "gui")
        self.assertEqual(cfg.get("service_interval_seconds"), 0)

    def test_load_and_save_mode(self):
        initial_data = {
            "mode": "service",
            "service_interval_seconds": 30
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("mode"), "service")
        self.assertEqual(cfg.get("execution_mode"), "service")
        self.assertEqual(cfg.get("service_interval_seconds"), 30)

        cfg.set("mode", "gui")
        cfg.save()

        with open(self.config_file, "r") as f:
            disk_data = json.load(f)
        self.assertEqual(disk_data["mode"], "gui")

    def test_mode_normalization(self):
        cfg = Config(config_path=self.config_file)
        for val in ["headless", "SERVICE", " daemon ", "cli", "background"]:
            cfg.set("mode", val)
            self.assertEqual(cfg.get("mode"), "service")

        for val in ["gui", "unknown", "", None]:
            cfg.set("mode", val)
            self.assertEqual(cfg.get("mode"), "gui")

    def test_service_interval_normalization(self):
        cfg = Config(config_path=self.config_file)
        cfg.set("service_interval_seconds", "45")
        self.assertEqual(cfg.get("service_interval_seconds"), 45)

        cfg.set("service_interval_seconds", -10)
        self.assertEqual(cfg.get("service_interval_seconds"), 0)

        cfg.set("service_interval_seconds", "invalid")
        self.assertEqual(cfg.get("service_interval_seconds"), 0)

    def test_load_execution_mode_alias(self):
        initial_data = {
            "execution_mode": "service"
        }
        with open(self.config_file, "w") as f:
            json.dump(initial_data, f)

        cfg = Config(config_path=self.config_file)
        self.assertEqual(cfg.get("mode"), "service")

    def test_container_and_mapping_protocol(self):
        cfg = Config(config_path=self.config_file)

        # Test __contains__
        self.assertIn("enable_gpu", cfg)
        self.assertIn("speed_multiplier", cfg)
        self.assertIn("blur_plates", cfg)
        self.assertIn("execution_mode", cfg)
        self.assertNotIn("non_existent_key", cfg)

        # Test __getitem__
        self.assertEqual(cfg["speed_multiplier"], 4.0)
        self.assertTrue(cfg["enable_gpu"])
        self.assertEqual(cfg["execution_mode"], "gui")
        self.assertFalse(cfg["blur_plates"])
        with self.assertRaises(KeyError):
            _ = cfg["non_existent_key"]

        # Test __setitem__
        cfg["speed_multiplier"] = 8.0
        self.assertEqual(cfg["speed_multiplier"], 8.0)
        self.assertEqual(cfg.get("speed_multiplier"), 8.0)

        cfg["blur_plates"] = True
        self.assertEqual(cfg["blur_mode"], 3)
        self.assertTrue(cfg["blur_plates"])

        # Test __iter__ and __len__
        keys = list(cfg)
        self.assertIn("speed_multiplier", keys)
        self.assertIn("enable_gpu", keys)
        self.assertEqual(len(cfg), len(cfg.settings))

        # Test mapping views
        self.assertEqual(set(cfg.keys()), set(cfg.settings.keys()))
        self.assertEqual(len(list(cfg.values())), len(cfg.settings))
        self.assertEqual(dict(cfg.items()), cfg.settings)


class TestMainWindowConfigInteractions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        import sys
        cls.app = QApplication.instance() or QApplication(sys.argv)

    @patch("gui.main_window.app_config.save")
    @patch("gui.main_window.QFileDialog.getExistingDirectory", return_value="/selected/input/dir")
    def test_select_input_does_not_save(self, mock_dialog, mock_save):
        from gui.main_window import MainWindow, app_config
        win = MainWindow()
        win.select_input()
        self.assertEqual(app_config.get("input_dir"), "/selected/input/dir")
        mock_save.assert_not_called()

    @patch("gui.main_window.app_config.save")
    @patch("gui.main_window.QFileDialog.getOpenFileName", return_value=("/selected/music.mp3", ""))
    def test_select_music_does_not_save(self, mock_dialog, mock_save):
        from gui.main_window import MainWindow, app_config
        win = MainWindow()
        win.select_music()
        self.assertEqual(app_config.get("music_path"), "/selected/music.mp3")
        mock_save.assert_not_called()

    @patch("gui.main_window.app_config.save")
    @patch("gui.main_window.ProcessingWorker")
    def test_start_processing_does_not_save(self, mock_worker_cls, mock_save):
        from gui.main_window import MainWindow, app_config
        mock_worker = MagicMock()
        mock_worker_cls.return_value = mock_worker

        app_config.set("input_dir", "/valid/dir")
        win = MainWindow()
        win.spin_speed.setValue(8.0)
        win.chk_blur.setChecked(False)

        win.start_processing()

        self.assertEqual(app_config.get("speed_multiplier"), 8.0)
        self.assertEqual(app_config.get("blur_mode"), 1)
        self.assertEqual(app_config.get("blur_plates"), False)
        mock_save.assert_not_called()

    def test_blur_radio_buttons_defaults_and_selection(self):
        from gui.main_window import MainWindow, app_config
        # Ensure default config blur_mode is 1
        app_config.set("blur_mode", 1)
        win = MainWindow()
        self.assertTrue(win.radio_no_blur.isChecked())
        self.assertFalse(win.radio_blur_vehicle.isChecked())
        self.assertFalse(win.radio_blur_plate.isChecked())
        self.assertEqual(win.get_blur_mode(), 1)

        # Select Blur vehicle
        win.radio_blur_vehicle.setChecked(True)
        self.assertEqual(win.get_blur_mode(), 2)

        # Select Blur number plate
        win.radio_blur_plate.setChecked(True)
        self.assertEqual(win.get_blur_mode(), 3)

        # Select Don't blur
        win.radio_no_blur.setChecked(True)
        self.assertEqual(win.get_blur_mode(), 1)

        # Test set_blur_mode
        win.set_blur_mode(2)
        self.assertTrue(win.radio_blur_vehicle.isChecked())
        self.assertEqual(win.get_blur_mode(), 2)

        win.set_blur_mode(3)
        self.assertTrue(win.radio_blur_plate.isChecked())
        self.assertEqual(win.get_blur_mode(), 3)

        win.set_blur_mode(1)
        self.assertTrue(win.radio_no_blur.isChecked())
        self.assertEqual(win.get_blur_mode(), 1)

    @patch("gui.main_window.app_config.save")
    def test_main_window_blur_human_face_ui(self, mock_save):
        from gui.main_window import MainWindow, app_config
        app_config.set("blur_human_face", False)
        win = MainWindow()
        self.assertFalse(win.chk_face_blur.isChecked())
        self.assertFalse(win.get_blur_human_face())

        win.set_blur_human_face(True)
        self.assertTrue(win.chk_face_blur.isChecked())
        self.assertTrue(win.get_blur_human_face())

        win.chk_face_blur.setChecked(False)
        self.assertFalse(win.get_blur_human_face())
        mock_save.assert_not_called()

    @patch("gui.main_window.app_config.save")
    def test_close_event_does_not_save(self, mock_save):
        from gui.main_window import MainWindow
        from PySide6.QtGui import QCloseEvent
        win = MainWindow()
        win.set_blur_human_face(True)
        event = QCloseEvent()
        win.closeEvent(event)
        mock_save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
