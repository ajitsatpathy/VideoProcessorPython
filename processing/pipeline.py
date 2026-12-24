import cv2
import os
from pathlib import Path
from utils.logger import logger
from utils.platform_utils import create_video_writer
from processing.motion_detector import MotionDetector
from processing.plate_detector import PlateDetector
from processing.face_detector import FaceDetector
from processing.audio_processor import AudioProcessor

class VideoPipeline:
    def __init__(self, config, progress_callback=None, log_callback=None, frame_callback=None):
        self.config = config
        self.progress_callback = progress_callback
        self.log_callback = log_callback
        self.frame_callback = frame_callback
        self.is_cancelled = False
        self.plate_detector = None
        self.face_detector = None

    def _log(self, message):
        logger.info(message)
        if self.log_callback:
            self.log_callback(message)

    def cancel(self):
        self.is_cancelled = True

    def run(self):
        input_dir_val = self.config.get("input_dir")
        if not input_dir_val:
            self._log("Error: No input directory specified.")
            return False

        input_dir = Path(os.path.expanduser(str(input_dir_val)))
        if not input_dir.exists() or not input_dir.is_dir():
            self._log(f"Error: Input directory does not exist or is not a directory: {input_dir}")
            return False

        output_dir = Path(os.path.expanduser(str(self.config.get("output_dir", "output"))))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        speed = self.config.get("speed_multiplier", 4.0)
        blur_mode = self.config.get("blur_mode")
        if blur_mode is None:
            blur_mode = 3 if self.config.get("blur_plates", False) else 1
        blur_mode_str = str(blur_mode).lower().strip()

        preview_enabled = self.config.get("enable_video_preview", self.config.get("enable_preview", False))
        music_path_val = self.config.get("music_path", "")
        music_path = Path(os.path.expanduser(str(music_path_val))) if music_path_val else None
        
        valid_exts = ['.mp4', '.mov', '.avi', '.mkv', '.m4v']
        # Filter out hidden files and macOS AppleDouble metadata files (e.g. ._*.mp4, .DS_Store)
        videos = sorted([
            f for f in input_dir.iterdir()
            if not f.name.startswith('.') and f.suffix.lower() in valid_exts
        ])
        
        if not videos:
            self._log("No valid video files found in the input directory.")
            return False

        self._log(f"Found {len(videos)} video files. Starting processing...")

        temp_output = output_dir / "temp_merged.mp4"
        final_output = output_dir / f"{self.config.get('output_filename', 'Timelapse')}.mp4"

        # Model loading logic:
        # Load only the model based on blur_mode selection:
        # 1) Don't blur (don't load these models)
        # 2) Blur vehicle (use yolov8n)
        # 3) Blur number plate (use license_plate_detector)
        if blur_mode_str in ("2", "vehicle"):
            self._log("Vehicle blurring is enabled. Loading vehicle detection model (yolov8n)...")
            plate_kwargs = {"mode": "vehicle"}
            if hasattr(self.config, "__contains__") and "enable_gpu" in self.config:
                plate_kwargs["enable_gpu"] = self.config["enable_gpu"]
            elif hasattr(self.config, "get") and self.config.get("enable_gpu") is not None:
                plate_kwargs["enable_gpu"] = self.config.get("enable_gpu")
            self.plate_detector = PlateDetector(**plate_kwargs)
            if self.plate_detector.use_yolo and self.plate_detector.model:
                self._log("Vehicle detection model loaded successfully.")
            else:
                self._log("Warning: Vehicle detection model could not be loaded.")
        elif blur_mode_str in ("3", "plate"):
            self._log("License plate blurring is enabled. Loading plate detection model...")
            plate_kwargs = {"mode": "plate"}
            if hasattr(self.config, "__contains__") and "enable_gpu" in self.config:
                plate_kwargs["enable_gpu"] = self.config["enable_gpu"]
            elif hasattr(self.config, "get") and self.config.get("enable_gpu") is not None:
                plate_kwargs["enable_gpu"] = self.config.get("enable_gpu")
            self.plate_detector = PlateDetector(**plate_kwargs)
            if self.plate_detector.use_yolo and self.plate_detector.model:
                self._log("License plate detection model loaded successfully.")
            elif self.plate_detector.cascade:
                self._log("Haar Cascade plate detection model loaded as fallback.")
            else:
                self._log("Warning: License plate detection model could not be loaded.")
        else:
            self._log("Blurring is disabled. Skipping model loading.")
            self._log("License plate blurring is disabled. Skipping model loading.")
            self.plate_detector = None

        plate_detector = self.plate_detector

        # Human Face Model loading logic:
        blur_human_face = self.config.get("blur_human_face", False)
        if isinstance(blur_human_face, str):
            blur_human_face = blur_human_face.lower().strip() in ("true", "1", "yes", "on")
        blur_human_face = bool(blur_human_face)

        if blur_human_face:
            self._log("Face blur enabled")
            self._log("Loading face detection model...")
            self.face_detector = FaceDetector(
                model_path=self.config.get("face_model_path", None),
                enabled=True,
                enable_gpu=self.config.get("enable_gpu", True)
            )
            if self.face_detector.model:
                self._log("Face detection model loaded")
            else:
                self._log("Warning: Face detection model could not be loaded.")
        else:
            self._log("Face blur disabled")
            self.face_detector = None

        face_detector = self.face_detector
        
        # Read first readable video to probe frame dimensions and framerate
        width, height, fps = 0, 0, 30.0
        for v in videos:
            cap = cv2.VideoCapture(str(v))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                f = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                if w > 0 and h > 0:
                    width, height = w, h
                    fps = float(f) if f and f > 0 else 30.0
                    break
            else:
                cap.release()

        if width <= 0 or height <= 0:
            self._log("Error: Could not read video dimensions from input video files.")
            return False

        # Output writer with platform-optimized fourcc codec (avc1 on macOS, mp4v on Windows/Linux)
        try:
            out, active_codec = create_video_writer(temp_output, fps, width, height)
            self._log(f"Video writer initialized using codec '{active_codec}'.")
        except Exception as e:
            self._log(f"Error initializing VideoWriter: {e}")
            return False

        total_videos = len(videos)
        frame_skip = int(speed) if speed >= 1 else 1

        for i, video_path in enumerate(videos):
            if self.is_cancelled:
                self._log("Processing cancelled by user.")
                break

            self._log(f"Processing video {i+1} of {total_videos}: {video_path.name}")
            if face_detector:
                face_detector.reset_tracking()
                self._log("Applying face blur...")
                logger.info("Applying face blur on frames")

            cap = cv2.VideoCapture(str(video_path))
            
            # Motion detector per video or global? Let's do per video for simplicity, 
            # or global to handle stops across file splits. We'll do global instance.
            motion_detector = MotionDetector(
                threshold=self.config.get("motion_threshold", 150000),
                min_stationary_frames=int(self.config.get("min_stationary_seconds", 3.0) * fps)
            )

            frame_count = 0
            while cap.isOpened():
                if self.is_cancelled:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # 1. Motion Detection
                is_stationary = motion_detector.is_stationary(frame)
                if is_stationary:
                    # Skip frame if stationary
                    continue

                # 2. Time-lapse (Frame skipping)
                if frame_count % frame_skip != 0:
                    continue

                # 3. Plate Blurring
                if blur_mode_str not in ("1", "none", "false", "0") and plate_detector:
                    frame = plate_detector.blur_plates(frame)

                # 4. Human Face Blurring
                if blur_human_face and face_detector:
                    frame = face_detector.blur_faces(frame)

                # Ensure frame matches output dimensions
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                # Write frame
                out.write(frame)

                # Send preview to GUI (throttle to avoid UI freeze)
                if preview_enabled and self.frame_callback and frame_count % (frame_skip * 5) == 0:
                    # Resize for preview
                    preview = cv2.resize(frame, (640, 360))
                    # Convert BGR to RGB for Qt
                    preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                    self.frame_callback(preview)

            cap.release()
            
            if self.progress_callback:
                self.progress_callback(int(((i + 1) / total_videos) * 100))

        out.release()

        if blur_human_face and face_detector:
            self._log("Face blur completed")

        if self.is_cancelled:
            if temp_output.exists():
                os.remove(temp_output)
            return False

        # Post-Processing: Audio Overlay
        if music_path and music_path.exists():
            self._log("Starting audio mixing phase...")
            success = AudioProcessor.add_background_music(
                str(temp_output), 
                str(music_path), 
                str(final_output),
                volume=self.config.get("music_volume", 0.5)
            )
            if success and temp_output.exists():
                os.remove(temp_output)
            elif not success:
                self._log("Warning: Audio mixing failed. Preserving video without background music.")
                if temp_output.exists():
                    os.replace(temp_output, final_output)
        else:
            self._log("No valid music path provided. Renaming temp file to final output.")
            if temp_output.exists():
                os.replace(temp_output, final_output)

        self._log("Processing completed successfully.")
        return True
