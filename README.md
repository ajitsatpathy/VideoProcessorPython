# VideoProcessor Time-Lapse Generator

A professional desktop application for processing dashcam videos. Merges multiple recordings, generates configurable time-lapses, removes stationary segments, blurs license plates using object detection, and overlays background music.

## Features
- **Batch Processing:** Handles 100+ videos, merging them sequentially.
- **Stationary Segment Removal:** Uses OpenCV frame differencing to detect when the car is stopped (e.g., at traffic lights) and cuts/speeds up those segments.
- **Privacy Blurring Options (`blur_mode: 1, 2, or 3`):**
  - **1 (Don't blur):** Default setting; skips loading any detection models into memory.
  - **2 (Blur vehicle):** Detects and blurs vehicles using YOLOv8n (`models/yolo/yolov8n.pt`).
  - **3 (Blur number plate):** Detects and blurs license plates using `license_plate_detector.pt` (with Haar Cascade fallback).
- **Optional Human Face Blurring (`blur_human_face: false`):**
  - Detects, tracks, and blurs human faces in processed frames while leaving the rest of the frame untouched.
  - Supports multiple faces in a single frame with inter-frame face tracking.
  - Unchecked by default. Loaded lazily only when enabled.
- **Time-Lapse Generation:** Configurable speed multipliers (2x, 4x, etc.).
- **Audio Processing:** Adds background music (looping/trimming automatically).
- **GUI:** Modern PySide6 interface with real-time logging and preview.

## Installation

1. Install Python 3.11+.
2. Install FFmpeg and ensure it's added to your system `PATH`.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application either from the built executable or
   directly with Python via the virtual environment:

  Option 1: Run the Built Executable
   ```bash
   .\dist\VideoProcessor\VideoProcessor.exe 
   ```

  Option 2: Run via Python in the Virtual Environment
   ```bash
   1 .\.venv\Scripts\Activate.ps1
   2 python main.py
  (Or directly in one command without activating:
  ```
2. Select your Input directory containing the dashcam videos.
3. Configure your output settings (speed, music, thresholds).
4. Click **Start Processing**.

## Notes
- Depending on the selected blurring option, only the required model is loaded into memory:
  - If **Don't blur** is selected, no AI models are loaded.
  - If **Blur vehicle** is selected, only `models/yolo/yolov8n.pt` is loaded.
  - If **Blur number plate** is selected, only `models/yolo/license_plate_detector.pt` is loaded (with Haar Cascade fallback). Custom fine-tuned weights can also be placed at `models/yolo/license_plate_detector.pt` or `models/yolo/plate.pt`.
- **Human Face Blurring Details:**
  - **Model Selection:** Uses OpenCV YuNet Face Detector (`models/face_detection/face_detection_yunet_2023mar.onnx`). It is a 100% free, lightweight (~230 KB), high-performance local ONNX model executed natively via OpenCV's `cv2.FaceDetectorYN` without requiring external cloud services or heavy dependencies. If absent, the application can auto-download the model directly to `models/face_detection/`.
  - **Lazy Loading:** The face detection model is NEVER loaded during application startup. Memory and network resources are only allocated when the "Blur Human Face" checkbox is enabled (`blur_human_face == true`). If unchecked, face detection logic is completely bypassed with zero CPU or memory footprint.
  - **Performance Impact & Tracking:** Optimized for long dashcam videos and batch processing of 100+ videos. The detector instance is initialized once and reused across all video frames to prevent reloading overhead. Bounded multi-object tracking tracks face locations across frames, predicts motion, eliminates visual flickering, and supports GPU acceleration when CUDA-enabled OpenCV builds are present.

