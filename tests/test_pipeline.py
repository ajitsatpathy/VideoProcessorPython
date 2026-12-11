import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

from processing.pipeline import VideoPipeline
from utils.config import Config

class TestVideoPipelineModelLoading(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.temp_dir.name) / "input"
        self.output_dir = Path(self.temp_dir.name) / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()

        # Create a tiny valid dummy MP4 video file so pipeline passes the video search
        dummy_video_path = self.input_dir / "test_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(dummy_video_path), fourcc, 10, (100, 100))
        for _ in range(5):
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            out.write(frame)
        out.release()

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_plates_is_true(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_plates": True,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="plate")
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("License plate blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_is_vehicle(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": "vehicle",
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="vehicle")
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("Vehicle blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_is_plate(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": "plate",
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="plate")
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("License plate blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_not_loaded_when_blur_plates_is_false(self, mock_audio, mock_plate_detector_cls):
        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_plates": False,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        # Verify PlateDetector was NEVER instantiated
        mock_plate_detector_cls.assert_not_called()
        self.assertIsNone(pipeline.plate_detector)
        self.assertTrue(any("Skipping model loading." in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_not_loaded_when_blur_mode_is_none(self, mock_audio, mock_plate_detector_cls):
        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": "none",
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_not_called()
        self.assertIsNone(pipeline.plate_detector)
        self.assertTrue(any("Blurring is disabled. Skipping model loading." in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_not_loaded_when_blur_mode_is_1(self, mock_audio, mock_plate_detector_cls):
        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": 1,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_not_called()
        self.assertIsNone(pipeline.plate_detector)
        self.assertTrue(any("Blurring is disabled. Skipping model loading." in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_is_2(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": 2,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="vehicle")
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("Vehicle blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_is_3(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": 3,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="plate")
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("License plate blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.FaceDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_face_model_not_loaded_when_blur_human_face_is_false(self, mock_audio, mock_face_detector_cls):
        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_human_face": False,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_face_detector_cls.assert_not_called()
        self.assertIsNone(pipeline.face_detector)
        self.assertTrue(any("Face blur disabled" in msg for msg in logs))

    @patch("processing.pipeline.FaceDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_face_model_loaded_when_blur_human_face_is_true(self, mock_audio, mock_face_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_faces.side_effect = lambda f: f
        mock_face_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_human_face": True,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_face_detector_cls.assert_called_once()
        self.assertIsNotNone(pipeline.face_detector)
        mock_detector_instance.reset_tracking.assert_called()
        self.assertTrue(mock_detector_instance.blur_faces.called)
        self.assertTrue(any("Face blur enabled" in msg for msg in logs))
        self.assertTrue(any("Loading face detection model..." in msg for msg in logs))
        self.assertTrue(any("Face detection model loaded" in msg for msg in logs))
        self.assertTrue(any("Applying face blur..." in msg for msg in logs))
        self.assertTrue(any("Face blur completed" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_vehicle_with_config_instance(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        cfg = Config()
        cfg.set("input_dir", str(self.input_dir))
        cfg.set("output_dir", str(self.output_dir))
        cfg.set("blur_mode", 2)
        cfg.set("enable_gpu", True)
        pipeline = VideoPipeline(cfg, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="vehicle", enable_gpu=True)
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("Vehicle blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_blur_mode_plate_with_config_instance(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        cfg = Config()
        cfg.set("input_dir", str(self.input_dir))
        cfg.set("output_dir", str(self.output_dir))
        cfg.set("blur_mode", 3)
        cfg.set("enable_gpu", False)
        pipeline = VideoPipeline(cfg, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="plate", enable_gpu=False)
        self.assertIsNotNone(pipeline.plate_detector)
        self.assertTrue(any("License plate blurring is enabled" in msg for msg in logs))
        self.assertTrue(any("loaded successfully" in msg for msg in logs))

    @patch("processing.pipeline.PlateDetector")
    @patch("processing.pipeline.AudioProcessor.add_background_music", return_value=True)
    def test_model_loaded_when_enable_gpu_explicitly_passed_in_dict(self, mock_audio, mock_plate_detector_cls):
        mock_detector_instance = MagicMock()
        mock_detector_instance.use_yolo = True
        mock_detector_instance.model = MagicMock()
        mock_detector_instance.blur_plates.side_effect = lambda f: f
        mock_plate_detector_cls.return_value = mock_detector_instance

        logs = []
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "blur_mode": "vehicle",
            "enable_gpu": False,
            "speed_multiplier": 1.0
        }
        pipeline = VideoPipeline(config, log_callback=logs.append)
        result = pipeline.run()

        self.assertTrue(result)
        mock_plate_detector_cls.assert_called_once_with(mode="vehicle", enable_gpu=False)
        self.assertIsNotNone(pipeline.plate_detector)

if __name__ == "__main__":
    unittest.main()
