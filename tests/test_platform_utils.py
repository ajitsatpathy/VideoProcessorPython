import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from utils.platform_utils import (
    create_video_writer,
    find_ffmpeg_executable,
    get_opencv_dnn_backend_target,
    get_os_name,
    get_preferred_video_codecs,
    get_project_root,
    get_torch_device,
    is_macos,
    is_windows,
    resolve_project_path,
)
from processing.pipeline import VideoPipeline
from processing.plate_detector import PlateDetector


class TestPlatformUtils(unittest.TestCase):

    def test_project_root_resolution(self):
        root = get_project_root()
        self.assertTrue(root.exists())
        self.assertTrue((root / "main.py").exists() or (root / "utils").exists())

    def test_os_detection(self):
        with patch("sys.platform", "darwin"):
            self.assertTrue(is_macos())
            self.assertFalse(is_windows())
            self.assertEqual(get_os_name(), "macos")

        with patch("sys.platform", "win32"):
            self.assertFalse(is_macos())
            self.assertTrue(is_windows())
            self.assertEqual(get_os_name(), "windows")

        with patch("sys.platform", "linux"):
            self.assertFalse(is_macos())
            self.assertFalse(is_windows())
            self.assertEqual(get_os_name(), "linux")

    def test_preferred_video_codecs_per_os(self):
        with patch("sys.platform", "darwin"):
            codecs = get_preferred_video_codecs()
            self.assertEqual(codecs[0], "avc1")
            self.assertIn("mp4v", codecs)

        with patch("sys.platform", "win32"):
            codecs = get_preferred_video_codecs()
            self.assertEqual(codecs[0], "mp4v")
            self.assertIn("avc1", codecs)

    def test_torch_device_selection(self):
        # 1. GPU disabled
        self.assertEqual(get_torch_device(enable_gpu=False), "cpu")

        # 2. CUDA available (Windows/Linux)
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        with patch.dict("sys.modules", {"torch": mock_torch}):
            device = get_torch_device(enable_gpu=True)
            self.assertEqual(device, "cuda")

        # 3. Apple Silicon MPS available (macOS)
        mock_torch_mps = MagicMock()
        mock_torch_mps.cuda.is_available.return_value = False
        mock_torch_mps.backends.mps.is_available.return_value = True
        with patch.dict("sys.modules", {"torch": mock_torch_mps}):
            device = get_torch_device(enable_gpu=True)
            self.assertEqual(device, "mps")
            self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")

        # 4. Neither available -> CPU
        mock_torch_cpu = MagicMock()
        mock_torch_cpu.cuda.is_available.return_value = False
        mock_torch_cpu.backends.mps.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": mock_torch_cpu}):
            device = get_torch_device(enable_gpu=True)
            self.assertEqual(device, "cpu")

    def test_opencv_dnn_target_selection(self):
        # Without CUDA or on macOS: CPU
        backend, target = get_opencv_dnn_backend_target(enable_gpu=True)
        self.assertEqual(backend, cv2.dnn.DNN_BACKEND_OPENCV)
        self.assertEqual(target, cv2.dnn.DNN_TARGET_CPU)

        # With simulated CUDA
        with patch.object(cv2, "cuda", create=True) as mock_cuda:
            mock_cuda.getCudaEnabledDeviceCount.return_value = 1
            backend_cuda, target_cuda = get_opencv_dnn_backend_target(enable_gpu=True)
            self.assertEqual(backend_cuda, cv2.dnn.DNN_BACKEND_CUDA)
            self.assertEqual(target_cuda, cv2.dnn.DNN_TARGET_CUDA)

    def test_find_ffmpeg_executable_macos_candidates(self):
        with patch("sys.platform", "darwin"):
            with patch("shutil.which", return_value=None):
                with patch("imageio_ffmpeg.get_ffmpeg_exe", side_effect=Exception("not found")):
                    with patch("os.path.exists", side_effect=lambda p: p == "/opt/homebrew/bin/ffmpeg"):
                        with patch("os.access", return_value=True):
                            ffmpeg_path = find_ffmpeg_executable()
                            self.assertEqual(ffmpeg_path, "/opt/homebrew/bin/ffmpeg")

    def test_find_ffmpeg_executable_windows_candidates(self):
        with patch("sys.platform", "win32"):
            with patch("shutil.which", return_value=None):
                with patch("imageio_ffmpeg.get_ffmpeg_exe", side_effect=Exception("not found")):
                    with patch("os.path.exists", side_effect=lambda p: p == r"C:\ffmpeg\bin\ffmpeg.exe"):
                        ffmpeg_path = find_ffmpeg_executable()
                        self.assertEqual(ffmpeg_path, r"C:\ffmpeg\bin\ffmpeg.exe")

    def test_create_video_writer(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test_out.mp4"
            writer, codec = create_video_writer(out_file, fps=25.0, width=64, height=64)
            self.assertTrue(writer.isOpened())
            self.assertIn(codec, ["mp4v", "avc1", "H264", "XVID"])
            # Write a single frame
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            writer.write(frame)
            writer.release()
            self.assertTrue(out_file.exists())
            self.assertGreater(out_file.stat().st_size, 0)

    def test_resolve_project_path(self):
        self.assertIsNone(resolve_project_path(None))
        self.assertIsNone(resolve_project_path(""))

        # Relative model path should resolve to existing file
        model_p = resolve_project_path("models/yolo/yolov8n.pt")
        self.assertIsNotNone(model_p)
        self.assertTrue(model_p.exists())

    def test_pipeline_filters_macos_appledouble_and_hidden_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_dir = Path(tmp_dir) / "input"
            out_dir = Path(tmp_dir) / "output"
            in_dir.mkdir()
            out_dir.mkdir()

            # Create dummy regular video
            vid_real = in_dir / "clip_01.mp4"
            w = cv2.VideoWriter(str(vid_real), cv2.VideoWriter_fourcc(*"mp4v"), 10, (50, 50))
            w.write(np.zeros((50, 50, 3), dtype=np.uint8))
            w.release()

            # Create macOS metadata AppleDouble file and .DS_Store
            appledouble = in_dir / "._clip_01.mp4"
            appledouble.write_bytes(b"AppleDouble dummy content")
            ds_store = in_dir / ".DS_Store"
            ds_store.write_bytes(b"DS_Store dummy content")

            cfg = {
                "input_dir": str(in_dir),
                "output_dir": str(out_dir),
                "speed_multiplier": 1.0,
                "blur_mode": 1,
            }
            pipeline = VideoPipeline(cfg)
            success = pipeline.run()
            self.assertTrue(success)

            # Ensure output was generated
            final_file = out_dir / "Timelapse.mp4"
            self.assertTrue(final_file.exists())

    def test_plate_detector_cross_platform_device_param(self):
        # Test explicit device passing
        detector = PlateDetector(mode="vehicle", enable_gpu=True, device="cpu")
        self.assertEqual(detector.device, "cpu")

        # Test enable_gpu=False forces cpu
        detector_cpu = PlateDetector(mode="vehicle", enable_gpu=False)
        self.assertEqual(detector_cpu.device, "cpu")


if __name__ == "__main__":
    unittest.main()
