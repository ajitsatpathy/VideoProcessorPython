# VideoProcessor Time-Lapse Generator

A desktop application designed for automated processing of dashcam footage archives. It consolidates sequential multi-clip road recordings into condensed time-lapses, detects and excises stationary periods (such as red lights and heavy congestion), selectively obscures vehicle identifiers and human faces using local computer vision models, and muxes synchronized background music.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Architecture Overview](#architecture-overview)
4. [Folder Structure](#folder-structure)
5. [Application Workflow](#application-workflow)
6. [Configuration Guide](#configuration-guide)
7. [User Interface Documentation](#user-interface-documentation)
8. [Processing Modules](#processing-modules)
9. [AI Models](#ai-models)
10. [Logging Documentation](#logging-documentation)
11. [Error Handling](#error-handling)
12. [Performance Characteristics](#performance-characteristics)
13. [Dependency Documentation](#dependency-documentation)
14. [Developer Guide](#developer-guide)
15. [LLM Context](#llm-context)
16. [Feature Dependency Matrix](#feature-dependency-matrix)
17. [Known Limitations](#known-limitations)
18. [Future Enhancements](#future-enhancements)

---

## Project Overview

### Purpose
Modern dashcams record driving sessions in segmented clips (typically 1 to 5 minutes each), generating hundreds of gigabytes of raw footage. Reviewing or sharing this footage is inefficient due to long periods of stationary wait time, massive cumulative playback durations, and privacy concerns regarding visible license plates and human faces. 

**VideoProcessor Time-Lapse Generator** automates the entire transformation pipeline into a single, compact, privacy-compliant, and visually compelling summary video without requiring cloud uploads or commercial video editing software.

### Target Users
- **Commuters & Road Trippers:** Transform multi-hour drives into concise, watchable time-lapses.
- **Fleet & Safety Managers:** Review long route histories while stripping out idle vehicle downtime.
- **Content Creators & Vloggers:** Prepare footage for public sharing with automated privacy protection.
- **Academic & Transportation Researchers:** Batch-preprocess raw driving archives for road condition analysis.

### Main Use Cases
- Merging 100+ split dashcam video clips into a single contiguous time-lapse video.
- Automatically cutting out vehicle idling (traffic signals, parking, gridlock).
- Obscuring vehicle license plates or entire vehicles for privacy compliance.
- Obscuring human faces (pedestrians, cyclists, drivers) with inter-frame tracking.
- Adding custom background music with automated looping, audio normalization, and trim-to-fit.

### Supported Formats
- **Input Video Formats:** `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v` (scanned case-insensitively, automatically ignoring macOS `._*` AppleDouble metadata and `.DS_Store` files).
- **Input Audio Formats:** `.mp3`, `.wav`, `.aac`, `.m4a`, `.flac`.
- **Output Video Format:** Contiguous `.mp4` container (video encoded using `avc1` / H.264 on macOS for QuickTime Player compatibility, or `mp4v` on Windows/Linux; final remux encoded with `aac` stereo audio via FFmpeg).

---

## Key Features

| Feature | Supported | Description |
| :--- | :---: | :--- |
| **Cross-Platform OS Support** | Yes | Full native support for Windows and macOS (Intel & Apple Silicon M-series). |
| **Multi-Video Batch Merge** | Yes | Sequentially discovers, orders, and concatenates 100+ split recording files. |
| **Time-Lapse Speedup** | Yes | Configurable speed multipliers (1.0x to 32.0x) via deterministic frame skipping. |
| **Stationary Clip Removal** | Yes | Frame differencing calculates motion scores; trims stopped footage (e.g., traffic signals). |
| **Configurable Still Threshold** | Yes | Configurable minimum stationary duration threshold (default: 3.0 seconds). |
| **Vehicle Blurring** | Yes | Detects cars, buses, trucks, and motorcycles using Ultralytics YOLOv8n and blurs ROIs. |
| **License Plate Blurring** | Yes | Detects vehicle number plates using fine-tuned YOLOv8 with Haar Cascade fallback. |
| **Human Face Blurring** | Yes | Detects and blurs human faces using OpenCV YuNet ONNX with multi-face tracking. |
| **Inter-Frame Face Tracking** | Yes | Temporal IoU association tracker smooths bounding boxes and prevents frame flicker. |
| **Strict Lazy Loading** | Yes | Detection models are loaded into memory only when explicitly enabled in settings. |
| **Background Music Overlay** | Yes | Seamlessly loops, trims, and adjusts the volume of an external audio track via FFmpeg. |
| **Live GUI Video Preview** | Yes | Optional downscaled (640x360 RGB) real-time preview throttled to maintain high processing throughput. |
| **Threaded GUI Execution** | Yes | Pipeline executes on a dedicated `QThread`, keeping the PySide6 UI responsive. |
| **Safe Cancellation** | Yes | Safe mid-process cancellation with immediate cleanup of partial temporary artifacts. |
| **Hardware GPU Support** | Yes | Automatically detects and uses NVIDIA CUDA on Windows or Apple Silicon Metal (MPS) on macOS. |
| **Runtime Persistence Decoupling**| Yes | UI settings update runtime in-memory configuration without overwriting `config.json` on disk. |

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph UI ["User Interface Layer (PySide6)"]
        MW[MainWindow]
        PW[ProcessingWorker QThread]
        MW -->|Start / Cancel Signals| PW
        PW -->|Progress / Logs / Preview Signals| MW
    end

    subgraph Pipeline ["Processing Engine"]
        VP[VideoPipeline]
        PW -->|Instantiates & Runs| VP
    end

    subgraph Detectors ["Feature Detection & Tracking"]
        MD[MotionDetector<br/>OpenCV Frame Diff]
        PD[PlateDetector<br/>YOLOv8 / Haar Cascade]
        FD[FaceDetector<br/>OpenCV YuNet + _FaceTrack]
    end

    subgraph Models ["Model Storage (models/)"]
        M1[models/yolo/yolov8n.pt]
        M2[models/yolo/license_plate_detector.pt]
        M3[models/face_detection/face_detection_yunet_2023mar.onnx]
    end

    subgraph Post ["Audio Post-Processing"]
        AP[AudioProcessor<br/>FFmpeg Engine]
    end

    subgraph Storage ["File System"]
        IV[Input Videos Directory]
        CFG[config.json]
        TMP[output/temp_merged.mp4]
        OUT[output/Final_Timelapse.mp4]
        LOG[logs/processor_TIMESTAMP.log]
    end

    CFG --> MW
    IV --> VP
    VP --> MD
    VP -->|Conditional| PD
    VP -->|Conditional| FD
    M1 -.->|Lazy Load| PD
    M2 -.->|Lazy Load| PD
    M3 -.->|Lazy Load / Auto Download| FD
    VP -->|Writes Video Stream| TMP
    TMP --> AP
    AP -->|Muxes Audio & Video| OUT
    VP --> LOG
```

---

## Folder Structure

```
VideoProcessorPython/
├── config.json                     # Default application configuration file
├── main.py                         # Application entrypoint (QApplication bootstrap)
├── README.md                       # Single source of truth documentation
├── requirements.txt                # Python package dependencies
├── gui/                            # GUI Layer (PySide6 / Qt)
│   ├── main_window.py              # Main window layout, widgets, styles, and worker thread
│   └── assets/                     # Vector UI icons
│       ├── checkmark.svg           # Checkbox indicator mark
│       ├── down_arrow.svg          # Spinbox down arrow
│       └── up_arrow.svg            # Spinbox up arrow
├── models/                         # Local pre-trained and fine-tuned weights
│   ├── face_detection/             # Face detection models
│   │   └── face_detection_yunet_2023mar.onnx # OpenCV YuNet ONNX model (232 KB)
│   └── yolo/                       # Ultralytics YOLO models
│       ├── license_plate_detector.pt # Fine-tuned YOLOv8 license plate detector
│       └── yolov8n.pt              # Standard YOLOv8 nano object detector
├── output/                         # Target destination for generated videos (git-ignored)
├── logs/                           # Runtime timestamped log files (git-ignored)
├── processing/                     # Core video transformation algorithms
│   ├── audio_processor.py          # FFmpeg audio looping, trimming, and overlay
│   ├── face_detector.py            # YuNet face detector with inter-frame IoU tracking
│   ├── motion_detector.py          # Frame-differencing stationary detector
│   ├── pipeline.py                 # Master VideoPipeline orchestration engine
│   └── plate_detector.py           # YOLO / Haar Cascade vehicle & plate detector
├── tests/                          # Unit and integration test suite
│   ├── test_audio_processor.py     # Audio overlay and fallback tests
│   ├── test_config.py              # Configuration parsing, serialization, and UI tests
│   ├── test_face_detector.py       # Face detection, tracking, bounds, and blur tests
│   ├── test_pipeline.py            # End-to-end pipeline execution and lazy-loading tests
│   ├── test_plate_detector.py      # Plate and vehicle blurring tests
│   └── test_processing_worker.py   # Background thread lifecycle and cancellation tests
└── utils/                          # Cross-cutting utility modules
    ├── config.py                   # Config management and normalization class
    └── logger.py                   # Centralized file and stream logger setup
```

---

## Application Workflow

1. **Bootstrap (`main.py`):**
   - Injects `truststore` into Python's default SSL context to prevent SSL certificate validation failures on corporate proxies when downloading models.
   - Sets environment variable `TF_CPP_MIN_LOG_LEVEL = '2'` to silence informational C++ logging.
   - Instantiates `QApplication` and launches `MainWindow`.

2. **Initialization (`gui/main_window.py`):**
   - Reads `config.json` via global singleton `app_config = Config()`.
   - Populates GUI fields with default or loaded values.
   - Injects custom dark-themed QSS styling referencing vector assets (`checkmark.svg`, `up_arrow.svg`, `down_arrow.svg`).

3. **User Action & Validation:**
   - User selects an input folder containing video files.
   - User configures speed multiplier, privacy blurring options, face blurring, and optional music.
   - User clicks **Start Processing**.
   - UI validates that `input_dir` is not empty. If valid, UI disables the Start button, enables the Cancel button, clears the log pane, and resets the progress bar.

4. **Background Thread Launch (`ProcessingWorker`):**
   - The worker thread isolates OpenCV and FFmpeg execution from the Qt event loop, preventing UI freezing.
   - Spawns `VideoPipeline` passing progress, logging, and preview callback delegates.

5. **Directory Discovery & Probing:**
   - Scans `input_dir` for files matching `.mp4`, `.mov`, `.avi`, `.mkv`.
   - Sorts filenames lexicographically to maintain chronological order.
   - Probes the first video using `cv2.VideoCapture` to extract reference dimensions (`width`, `height`) and frame rate (`fps`).

6. **Lazy Model Initialization:**
   - Evaluates `blur_mode`:
     - `1` / `"none"`: Skips model loading entirely (`self.plate_detector = None`).
     - `2` / `"vehicle"`: Instantiates `PlateDetector(mode="vehicle")`, loading `yolov8n.pt`.
     - `3` / `"plate"`: Instantiates `PlateDetector(mode="plate")`, loading `license_plate_detector.pt` (falling back to OpenCV Haar Cascade if YOLO fails).
   - Evaluates `blur_human_face`:
     - `True`: Instantiates `FaceDetector(enabled=True)`, locating or downloading YuNet ONNX weights and configuring CUDA DNN if available.
     - `False`: Sets `self.face_detector = None`, allocating zero memory.

7. **Video Concatenation & Transformation Loop:**
   - Creates an intermediate writer targeting `output/temp_merged.mp4` using the `mp4v` four-character code.
   - Calculates dynamic frame skip factor: `frame_skip = max(1, int(speed_multiplier))`.
   - Computes stationary threshold: `min_stationary_frames = int(min_stationary_seconds * fps)`.
   - Loops over every video file:
     - Resets `FaceDetector` active tracks (`reset_tracking()`) between video files.
     - For each frame read:
       1. **Stationary Detection:** `MotionDetector.is_stationary(frame)` compares blurred grayscale difference against `motion_threshold`. If idle duration exceeds `min_stationary_frames`, frame is discarded.
       2. **Time-Lapse Skipping:** Skips frames not matching `frame_count % frame_skip == 0`.
       3. **Vehicle / Plate Blur:** If enabled, detects vehicles or plates and applies Gaussian blur to the bounding box.
       4. **Face Blur & Tracking:** If enabled, detects faces, associates tracks via IoU, smooths coordinates, and applies Gaussian blur to face ROIs.
       5. **Frame Normalization:** Resizes frame if source dimensions diverge from reference.
       6. **Write Frame:** Appends processed frame to `temp_merged.mp4`.
       7. **Live Preview:** Throttled to every `(frame_skip * 5)` frames; converts BGR to RGB and scales to 640x360 for display in `lbl_preview`.
     - Emits progress percentage `int(((i + 1) / total_videos) * 100)`.

8. **Audio Muxing Phase (`AudioProcessor`):**
   - If `music_path` points to a valid file:
     - Invokes FFmpeg via `imageio_ffmpeg` or system binary.
     - Loops the audio track indefinitely (`stream_loop=-1`), scales volume, matches the video duration (`shortest=None`), copies the video stream (`vcodec='copy'`), and encodes audio as AAC (`acodec='aac'`).
     - Writes to `output/{output_filename}.mp4`.
     - Removes `temp_merged.mp4` upon success.
   - If no audio file is provided, renames `temp_merged.mp4` directly to `output/{output_filename}.mp4`.

9. **Completion & Cleanup:**
   - Emits `finished_signal(True)`.
   - UI restores button states and sets the progress bar to 100%.

---

## Configuration Guide

Configuration values are defined in `config.json` and loaded into memory via `utils/config.py`.

```json
{
    "mode": "gui",
    "service_interval_seconds": 0,
    "input_dir": "C:/workspacepython/Videos",
    "output_dir": "output",
    "output_filename": "Timelapse_output",
    "speed_multiplier": 3.0,
    "music_path": "C:/workspacepython/Audios/Track2.mp3",
    "music_volume": 0.5,
    "min_stationary_seconds": 3.0,
    "motion_threshold": 150000,
    "blur_mode": 1,
    "blur_human_face": false,
    "enable_gpu": true,
    "enable_video_preview": false
}
```

### Detailed Setting Specifications

| Setting Key | Type | Default | Valid Values | Description | Performance Impact |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `mode` | `str` | `"gui"` | `"gui"`, `"service"`, `"headless"` | Execution mode: desktop UI or headless background service. | Running in `"service"` mode bypasses Qt UI allocation and video preview overhead. |
| `service_interval_seconds` | `int` | `0` | $\ge 0$ | Polling interval for continuous service runs (`0` for run-once batch). | Zero overhead during idle sleep periods. |
| `input_dir` | `str` | `""` | Absolute or relative folder path | Path containing source video files. | I/O dependent. |
| `output_dir` | `str` | `"output"` | Valid directory path | Destination folder for merged output video. | Minimal. |
| `output_filename`| `str` | `"Timelapse_output"`| String filename without `.mp4` | Name given to the final rendered time-lapse. | None. |
| `speed_multiplier`| `float`| `4.0` | `1.0` to `32.0` | Frame-skip speedup factor (e.g., 4.0 skips 3 of every 4 frames). | High speedup reduces downstream detection and write overhead. |
| `music_path` | `str` | `""` | Path to `.mp3`, `.wav`, or `.aac` | Background music track to loop and overlay. | Negligible; handled during post-processing. |
| `music_volume` | `float`| `0.5` | `0.0` to `1.0` | Volume scaling multiplier applied to background music. | None. |
| `min_stationary_seconds`| `float`| `3.0` | Positive float ($\ge 0.1$) | Consecutive idle seconds required before stationary cutting activates. | None; evaluated during frame difference comparison. |
| `motion_threshold` | `int` | `150000` | Positive integer ($50000 - 500000$) | Sum of thresholded pixel differences below which a frame is considered still. | None. |
| `blur_mode` | `int` / `str`| `1` | `1` / `"none"`: Disabled<br/>`2` / `"vehicle"`: Blur vehicles<br/>`3` / `"plate"`: Blur license plates | Object detection mode for vehicles or plates. | **Mode 1:** 0% overhead.<br/>**Mode 2/3:** Adds 20–60 ms per frame on CPU. |
| `blur_human_face` | `bool` | `false` | `true`, `false` | Activates OpenCV YuNet human face detection and blurring. | Adds 20–30 ms per frame on CPU when enabled; 0% overhead when disabled. |
| `enable_gpu` | `bool` | `true` | `true`, `false` | Enables CUDA acceleration for YOLO (PyTorch) and YuNet (OpenCV DNN) if CUDA is present. | Drastically speeds up inference (3x-10x) on NVIDIA GPUs. |
| `enable_video_preview`| `bool`| `false` | `true`, `false` | Emits RGB frames to the GUI during processing. | Throttled preview reduces GUI overhead; disabling maximizes speed. |

> **Note on UI Configuration Persistence:**  
> When users adjust controls in the GUI (such as checking "Blur Human Face" or modifying the speed multiplier), settings are applied immediately to the running in-memory session. Following established project design, UI selections do not overwrite `config.json` on disk, ensuring predictable startup defaults.

---

## User Interface Documentation

The user interface is constructed with PySide6 and styled via an embedded dark theme stylesheet.

```
+-------------------------------------------------------------------------------+
|                      VideoProcessor Time-Lapse Generator                      |
+-------------------------------------------------------------------------------+
|  Configuration                                                                |
|  [Select Input Folder]        C:/workspacepython/Videos                       |
|  [Select Background Music]    C:/workspacepython/Audios/Track2.mp3            |
|  Speed Multiplier:            [ 4.00 ] [^][v]                                 |
|  Blurring:                    (o) Don't blur   ( ) Blur vehicle   ( ) Blur plate |
|  [ ] Blur Human Face   [ ] Enable Video Preview                               |
+-------------------------------------------------------------------------------+
|                                                                               |
|                             [ VIDEO PREVIEW ]                                 |
|                                                                               |
+-------------------------------------------------------------------------------+
| [2026-12-05 16:00:00] INFO - Found 12 video files. Starting processing...    |
| [2026-12-05 16:00:01] INFO - Face blur enabled                                |
| [2026-12-05 16:00:01] INFO - Loading face detection model...                  |
+-------------------------------------------------------------------------------+
| [==================================== 65% ===================               ] |
+-------------------------------------------------------------------------------+
|                     [ Start Processing ]       [ Cancel ]                     |
+-------------------------------------------------------------------------------+
```

### UI Controls Specification

1. **Select Input Folder (`btn_input`):**
   - **Type:** `QPushButton` triggering `QFileDialog.getExistingDirectory`.
   - **Displays:** Label showing current input path or `"Not selected"`.
   - **Default:** Loaded from `config.json` (`input_dir`).

2. **Select Background Music (`btn_music`):**
   - **Type:** `QPushButton` triggering `QFileDialog.getOpenFileName` (`*.mp3 *.wav *.aac`).
   - **Displays:** Label showing current audio path or `"Not selected"`.
   - **Default:** Loaded from `config.json` (`music_path`).

3. **Speed Multiplier (`spin_speed`):**
   - **Type:** `QDoubleSpinBox`.
   - **Range:** `1.0` to `32.0` in steps of `0.5`.
   - **Default:** `4.0` (or value from `config.json`).
   - **Visuals:** Custom dark-themed spinbox with SVG vector arrow indicators (`up_arrow.svg`, `down_arrow.svg`).

4. **Blurring Options (`blur_group`):**
   - **Type:** Exclusive `QButtonGroup` containing three `QRadioButton` widgets:
     - `radio_no_blur`: *"Don't blur"* (Mode `1`)
     - `radio_blur_vehicle`: *"Blur vehicle"* (Mode `2`)
     - `radio_blur_plate`: *"Blur number plate"* (Mode `3`)
   - **Default:** Mode `1` (*Don't blur*).
   - **Behavior:** Ensures only one vehicle/plate detection model can be active at a time.

5. **Blur Human Face Checkbox (`chk_face_blur`):**
   - **Type:** `QCheckBox`.
   - **Default:** Unchecked (`False`).
   - **Position:** Same row, immediately to the left of *Enable Video Preview*.
   - **Behavior:** Operates independently of the radio blur group. When checked, lazily initializes the YuNet face detector.

6. **Enable Video Preview Checkbox (`chk_preview`):**
   - **Type:** `QCheckBox`.
   - **Default:** Unchecked (`False`).
   - **Behavior:** Toggles live RGB preview streaming to `lbl_preview`.

7. **Video Preview Display (`lbl_preview`):**
   - **Type:** `QLabel` (Minimum height: 360 px, centered, solid black background).
   - **Behavior:** Renders scaled, aspect-ratio-preserved RGB frames emitted by the worker thread.

8. **Log Pane (`txt_logs`):**
   - **Type:** `QTextEdit` (Read-only, dark background `#1e1e1e`).
   - **Behavior:** Appends real-time operational messages emitted via `ProcessingWorker.log_signal`.

9. **Progress Bar (`progress_bar`):**
   - **Type:** `QProgressBar` (`0%` to `100%`).
   - **Behavior:** Reflects video completion percentage: `int(((i + 1) / total_videos) * 100)`.

10. **Action Buttons (`btn_start`, `btn_cancel`):**
    - `btn_start`: Validates configuration, instantiates `ProcessingWorker`, and begins execution. Disabled during processing.
    - `btn_cancel`: Dispatches cancellation request to the active pipeline. Enabled only during processing.

---

## Processing Modules

### 1. Master Pipeline (`processing/pipeline.py`)
- **Class:** `VideoPipeline(config, progress_callback=None, log_callback=None, frame_callback=None)`
- **Responsibilities:**
  - Manages end-to-end batch video processing lifecycle.
  - Probes input video metadata (`width`, `height`, `fps`).
  - Orchestrates lazy loading of plate and face models.
  - Coordinates motion filtering, frame skipping, blurring, and writing.
  - Dispatches FFmpeg audio post-processing.
- **Key Methods:**
  - `run() -> bool`: Executes processing synchronously on the caller's thread.
  - `cancel()`: Sets `self.is_cancelled = True`, terminating loops and cleaning up partial files.
  - `_log(message: str)`: Emits status messages to `logger.info` and GUI callback.

### 2. Motion Detector (`processing/motion_detector.py`)
- **Class:** `MotionDetector(threshold=150000, min_stationary_frames=90)`
- **Algorithm:**
  1. Converts input frame to grayscale and applies Gaussian blur `(21, 21)` to eliminate sensor noise.
  2. Computes absolute difference (`cv2.absdiff`) between consecutive blurred grayscale frames.
  3. Binarizes the difference map using a threshold of `25`.
  4. Accumulates binary pixel values (`np.sum(thresh)`).
  5. If delta sum is below `threshold`, increments `stationary_count`; otherwise resets count to `0`.
  6. Returns `True` (stationary) when `stationary_count >= min_stationary_frames`.
- **Inputs:** Raw BGR video frame (`np.ndarray`).
- **Outputs:** Boolean flag (`True` = stationary / drop frame).

### 3. Plate & Vehicle Detector (`processing/plate_detector.py`)
- **Class:** `PlateDetector(model_path=None, enabled=True, mode="plate", conf_threshold=0.4)`
- **Responsibilities:**
  - Detects license plates or whole vehicles using Ultralytics YOLOv8.
  - Automatically identifies whether custom weights are plate-specific or generic COCO models.
  - Maps vehicle classes (car=2, motorcycle=3, bus=5, truck=7) when in vehicle mode.
  - Provides fallback to OpenCV Haar Cascade (`haarcascade_russian_plate_number.xml`) if YOLO is unavailable.
  - Blurs bounding boxes using Gaussian blur with kernel dimensions proportional to ROI dimensions:
    $$\text{kernel\_size} = \max\left(15, \frac{\text{dim}}{3}\right) \mid 1$$
- **Inputs:** BGR frame (`np.ndarray`).
- **Outputs:** BGR frame with blurred vehicle/plate regions.

### 4. Human Face Detector & Tracker (`processing/face_detector.py`)
- **Class:** `FaceDetector(...)` and `_FaceTrack`
- **Responsibilities:**
  - Detects human faces using the OpenCV YuNet ONNX model via `cv2.FaceDetectorYN`.
  - Supports arbitrary frame resolutions via dynamic `detector.setInputSize((w, h))`.
  - Maintains inter-frame object tracks using greedy IoU matching ($\text{IoU} \ge 0.2$).
  - Smooths bounding box coordinates across frames using velocity filtering.
  - Extrapolates face positions during temporary detection dropouts (up to `max_disappeared=5` frames) to prevent unblurring flicker.
  - Applies selective Gaussian blur exclusively to the face bounding box with an 8% margin padding.
  - Strict lazy loading: bypasses all allocations when `enabled=False`.
- **Inputs:** BGR frame (`np.ndarray`).
- **Outputs:** BGR frame with blurred face regions; non-face pixels remain bitwise identical.

### 5. Audio Processor (`processing/audio_processor.py`)
- **Class:** `AudioProcessor`
- **Responsibilities:**
  - Resolves FFmpeg binary path via `imageio-ffmpeg` or system `shutil.which`.
  - Constructs and executes FFmpeg command pipeline:
    - Infinite stream looping: `stream_loop=-1`.
    - Volume filter: `'volume', volume`.
    - Trimming to shortest stream: `shortest=None`.
    - Stream copy for video: `vcodec='copy'`.
    - Audio re-encoding: `acodec='aac'`.
- **Inputs:** Video file path, audio file path, output destination, volume scale.
- **Outputs:** Boolean success indicator.

---

## AI Models

```
models/
├── yolo/
│   ├── license_plate_detector.pt      # Fine-tuned YOLOv8 License Plate Detector (~6.2 MB)
│   └── yolov8n.pt                     # Official Ultralytics YOLOv8 Nano (~6.2 MB)
└── face_detection/
    └── face_detection_yunet_2023mar.onnx # OpenCV YuNet Face Detector (~232 KB)
```

### Detailed Model Specifications

| Model | Framework | File Location | Purpose | Memory Footprint | GPU Support | Loading Behavior |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **YuNet Face Detector** | OpenCV DNN (ONNX) | `models/face_detection/face_detection_yunet_2023mar.onnx` | Human face detection & landmarks | $\approx 25\text{ MB}$ | Yes (`DNN_BACKEND_CUDA`) | Loaded on pipeline run only if `blur_human_face == true`. Auto-downloads from OpenCV Zoo if missing. |
| **YOLOv8 License Plate** | Ultralytics (PyTorch) | `models/yolo/license_plate_detector.pt` | License plate bounding box detection | $\approx 150\text{ MB}$ | Yes (CUDA via PyTorch) | Loaded on pipeline run only if `blur_mode == 3`. |
| **YOLOv8n Vehicle Detector** | Ultralytics (PyTorch) | `models/yolo/yolov8n.pt` | Car, bus, truck, motorcycle detection | $\approx 150\text{ MB}$ | Yes (CUDA via PyTorch) | Loaded on pipeline run only if `blur_mode == 2`. |
| **Haar Cascade Plate Fallback** | OpenCV Core | `cv2.data.haarcascades` | Secondary fallback for license plate detection | $\approx 5\text{ MB}$ | No (CPU only) | Instantiated only if YOLO license plate weights fail to load. |

---

## Logging Documentation

### Setup & Format
Centralized logging is established in `utils/logger.py`. Log entries are concurrently broadcast to:
1. Standard console stream (`sys.stdout`).
2. Timestamped log file: `logs/processor_YYYYMMDD_HHMMSS.log`.
3. PySide6 GUI status pane via `VideoPipeline.log_callback`.

**Format Specification:**
```
[YYYY-MM-DD HH:MM:SS] LEVEL - Message text
```

### Typical Operational Log Traces

```
[2026-12-05 16:10:35] INFO - Found 3 video files. Starting processing...
[2026-12-05 16:10:35] INFO - License plate blurring is enabled. Loading plate detection model...
[2026-12-05 16:10:36] INFO - YOLO model loaded from models/yolo/license_plate_detector.pt (mode=plate, is_plate_model=True)
[2026-12-05 16:10:36] INFO - License plate detection model loaded successfully.
[2026-12-05 16:10:36] INFO - Face blur enabled
[2026-12-05 16:10:36] INFO - Loading face detection model...
[2026-12-05 16:10:36] INFO - Face detection model loaded from models/face_detection/face_detection_yunet_2023mar.onnx
[2026-12-05 16:10:36] INFO - Processing video 1 of 3: 2026_1205_080001.mp4
[2026-12-05 16:10:36] INFO - Applying face blur...
[2026-12-05 16:10:36] INFO - Applying face blur on frames
[2026-12-05 16:11:02] INFO - Processing video 2 of 3: 2026_1205_080501.mp4
[2026-12-05 16:11:28] INFO - Processing video 3 of 3: 2026_1205_081001.mp4
[2026-12-05 16:11:55] INFO - Face blur completed
[2026-12-05 16:11:56] INFO - Starting audio mixing phase...
[2026-12-05 16:11:56] INFO - Adding background music: C:/Audios/Track2.mp3 to output/temp_merged.mp4
[2026-12-05 16:11:58] INFO - Background music added successfully.
[2026-12-05 16:11:58] INFO - Processing completed successfully.
```

---

## Error Handling

| Scenario | System Response | Recovery / User Impact |
| :--- | :--- | :--- |
| **Input Directory Missing / Invalid** | Logged to GUI: `"Error: Please select an input directory."` | Execution halts immediately before thread instantiation. |
| **No Video Files Found** | Logged: `"No valid video files found in the input directory."` | Pipeline returns `False`; UI notifies workflow failed. |
| **YOLO Weights Missing / Broken** | Warns: `"Failed to load YOLO model: ... Falling back to secondary detection methods."` | Falls back to OpenCV Haar Cascade classifier; continues processing. |
| **YuNet Weights Missing** | Attempts automatic download from official OpenCV Zoo repository. | Saves to `models/face_detection/face_detection_yunet_2023mar.onnx` and initializes. |
| **Corrupted Video Frame** | Frame read check `ret, frame = cap.read()` fails. | Breaks frame loop cleanly, releases reader, and advances to the next clip. |
| **Dimension Mismatches Across Videos** | Frame dimensions compared against reference width/height. | Mismatched frames are dynamically resized via `cv2.resize` to ensure output stream integrity. |
| **FFmpeg Not Installed / Missing** | Logged: `"Warning: Audio mixing failed. Preserving video without background music."` | Audio muxing is bypassed; `temp_merged.mp4` is preserved and renamed to final output. |
| **User Cancels Processing** | Sets `is_cancelled = True`; worker terminates loops. | Output writer is released, partial `temp_merged.mp4` is unlinked, and UI resets cleanly. |

---

## Performance Characteristics

### System Requirements & Recommendations
- **CPU:** Multi-core x86_64 processor (Intel Core i5/i7 8th Gen+ or AMD Ryzen 5/7+).
- **RAM:** Minimum 4 GB; 8 GB recommended for processing 1080p/4K dashcam streams.
- **GPU:** Optional. NVIDIA GPU with CUDA support provides 3x to 10x acceleration during YOLO and YuNet inference.
- **Storage:** Fast SSD recommended for high-bitrate video reading and writing.

### Bottleneck Analysis & Optimizations
1. **Frame Decoding & I/O:** Reading thousands of uncompressed frames is I/O intensive. Speed multipliers skip decoding work early in the pipeline via `frame_count % frame_skip != 0`.
2. **Stationary Trimming:** Bypasses neural inference entirely on stationary frames; motion analysis relies on lightweight Gaussian difference computations ($<1.0\text{ ms}$).
3. **Inference Throttling:** Detection models are completely excluded from memory when blurring is disabled.
4. **Inter-Frame Tracking:** The face tracker associates detections across frames in $<0.1\text{ ms}$, maintaining bounding box stability without requiring expensive re-identification networks.
5. **Preview Throttling:** Video preview updates are throttled to every `(frame_skip * 5)` frames to prevent Qt event loop saturation.

---

## Dependency Documentation

All project dependencies are specified in `requirements.txt`:

| Package | Version Constraint | Purpose in Project |
| :--- | :---: | :--- |
| `PySide6` | $\ge 6.5.0$ | Qt GUI toolkit (MainWindow, layout, widgets, signals, QThread worker). |
| `opencv-python` | $\ge 4.8.0$ | Computer vision engine (video capture/writing, motion detection, YuNet face detection). |
| `numpy` | $\ge 1.24.0$ | Array operations, coordinate manipulation, and frame differencing math. |
| `ultralytics` | $\ge 8.0.0$ | YOLOv8 inference framework for vehicle and license plate detection. |
| `ffmpeg-python` | $\ge 0.2.0$ | Python wrapper for building FFmpeg audio mixing pipelines. |
| `imageio-ffmpeg` | $\ge 0.4.8$ | Bundles platform-specific static FFmpeg binaries, eliminating manual system installations. |
| `tqdm` | $\ge 4.65.0$ | Progress tracking utility. |
| `truststore` | $\ge 0.9.0$ | Injects native system certificate stores into Python SSL to prevent SSL download errors. |

---

## Developer Guide

### 1. Environment Setup

```bash
# Clone repository
git clone https://github.com/ajitsatpathy/VideoProcessorPython.git
cd VideoProcessorPython

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Running the Application

VideoProcessor supports dual execution modes: **Desktop GUI** and **Headless Service**.

#### Mode 1: Desktop GUI
Launch the visual user interface (default):
```bash
# Direct run (when mode is "gui" in config.json)
python main.py

# Explicit GUI flag (overrides config.json)
python main.py --gui
```

#### Mode 2: Headless Service / Background Job
Run the processing engine headlessly without allocating PySide6 / Qt resources:
```bash
# Run as a service via CLI flag (overrides config.json)
python main.py --service

# Run as a service with a custom polling interval (in seconds)
python main.py --service --interval 60

# Run with a custom config file
python main.py --service --config path/to/my_config.json
```

> **Switching via `config.json`:**  
> You can switch the application mode without using CLI flags by editing `config.json`:
> - `"mode": "gui"` $\rightarrow$ starts the GUI.
> - `"mode": "service"` $\rightarrow$ runs headlessly as a service/batch processor.
> - `"service_interval_seconds": 0` $\rightarrow$ runs once over input videos and exits (ideal for Windows Task Scheduler / Cron).
> - `"service_interval_seconds": 30` $\rightarrow$ continuously polls the input directory every 30 seconds.

### 3. Running the Test Suite
The project uses Python's standard `unittest` framework with 100% offline-executable mocks:

```bash
# Run all tests
python -m unittest discover tests

# Run specific test suite
python -m unittest tests/test_face_detector.py
python -m unittest tests/test_pipeline.py
python -m unittest tests/test_config.py
```

### 4. Building Standalone Executable
You can package the application into a standalone executable using PyInstaller:

**On Windows:**
```powershell
pip install pyinstaller

pyinstaller --noconfirm --onedir --windowed `
    --name "VideoProcessor" `
    --add-data "models;models" `
    --add-data "gui/assets;gui/assets" `
    --add-data "config.json;." `
    main.py
```

**On macOS:**
```bash
pip install pyinstaller

pyinstaller --noconfirm --onedir --windowed \
    --name "VideoProcessor" \
    --add-data "models:models" \
    --add-data "gui/assets:gui/assets" \
    --add-data "config.json:." \
    main.py
```
Output binaries/bundles will be generated inside `dist/VideoProcessor/` (or `dist/VideoProcessor.app` on macOS).

---

## LLM Context

> **Special Section for AI Agents (Gemini, Claude, GPT, Copilot):**  
> Use this architectural summary to understand and modify the codebase without needing to read every file.

### Architectural Invariants
1. **Thread Separation:** All OpenCV loops and FFmpeg subprocesses MUST run inside `ProcessingWorker` (`QThread`), communicating strictly with `MainWindow` through Qt Signals (`progress_signal`, `log_signal`, `preview_signal`, `finished_signal`). Never invoke `VideoPipeline.run()` on the main GUI thread.
2. **Configuration Persistence:** UI changes update `app_config` in memory (`auto_save=False`). **DO NOT** add automatic calls to `app_config.save()` inside UI callbacks or `closeEvent` unless explicitly requested.
3. **Lazy Loading Contract:** Detection models must never load at application startup. They must instantiate only when their corresponding configuration flag is active (`blur_mode in (2, 3)` or `blur_human_face == True`). When disabled, detectors must be `None` and allocate 0 MB of VRAM/RAM.
4. **Frame Processing Order:** The frame processing pipeline inside `processing/pipeline.py` must strictly preserve this execution order:
   $$\text{Motion Check} \longrightarrow \text{Frame Skip} \longrightarrow \text{Plate/Vehicle Blur} \longrightarrow \text{Face Blur} \longrightarrow \text{Resize} \longrightarrow \text{Write} \longrightarrow \text{Preview}$$
5. **Detector Symmetry:** Detectors implement a `.blur_*([frame])` method that accepts and returns an `np.ndarray` BGR frame, modifying only bounding box ROIs while preserving all other pixels.

---

## Feature Dependency Matrix

| Feature | Primary Module | Model Weights | System Tool | Config Key |
| :--- | :--- | :--- | :--- | :--- |
| **Motion Cutting** | `processing/motion_detector.py` | None (Algorithmic) | OpenCV | `min_stationary_seconds`, `motion_threshold` |
| **Time-Lapse** | `processing/pipeline.py` | None (Frame Skip) | OpenCV | `speed_multiplier` |
| **Vehicle Blur** | `processing/plate_detector.py` | `models/yolo/yolov8n.pt` | PyTorch / CUDA | `blur_mode: 2` |
| **Plate Blur** | `processing/plate_detector.py` | `models/yolo/license_plate_detector.pt` | PyTorch / CUDA | `blur_mode: 3` |
| **Plate Fallback**| `processing/plate_detector.py` | `haarcascade_russian_plate_number.xml`| OpenCV | Fallback when YOLO load fails |
| **Face Blur** | `processing/face_detector.py` | `models/face_detection/face_detection_yunet_2023mar.onnx` | OpenCV DNN / CUDA | `blur_human_face: true` |
| **Audio Overlay** | `processing/audio_processor.py` | None | FFmpeg / `imageio_ffmpeg` | `music_path`, `music_volume` |
| **Live Preview** | `gui/main_window.py` | None | PySide6 | `enable_video_preview: true` |

---

## Known Limitations

1. **Sequential Frame Processing:** Video reading and detection are currently single-threaded per video file; multi-threaded frame pre-fetching is not yet implemented.
2. **Intermediate Codec Selection:** The initial merge step uses OpenCV's built-in `mp4v` codec for maximum cross-platform compatibility, which produces larger intermediate files than direct H.264/H.265 hardware encoders.
3. **Weather / Windshield Artifacts:** Severe weather (e.g., heavy rain with continuous windshield wiper movement) can occasionally register as vehicle motion in `MotionDetector`, preventing stationary segments from being cut.
4. **Extreme Face Angles:** The YuNet face detector is optimized for frontal and semi-profile views ($\pm 60^\circ$ yaw); extreme profile angles or heavy occlusions may escape detection.

---

## Future Enhancements

1. **Hardware-Accelerated Encoding (NVENC / QuickSync):** Direct H.264/HEVC encoding via hardware encoders during the video write phase.
2. **Multi-Camera Synchronization:** Synchronized front and rear dashcam merging with picture-in-picture (PiP) layout.
3. **Dynamic Motion Sensitivity Slider:** Expose real-time visual adjustment of motion detection sensitivity directly in the GUI.
4. **GPS & Telemetry HUD Overlay:** Parse companion `.gpx` or embedded NMEA metadata to overlay speedometers and route maps.
