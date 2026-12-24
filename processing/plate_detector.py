import os
import urllib.request
import cv2
import numpy as np

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

from pathlib import Path
from utils.logger import logger
from utils.platform_utils import get_project_root, get_torch_device

DEFAULT_PLATE_MODEL_PATH = "models/yolo/license_plate_detector.pt"
FALLBACK_COCO_MODEL_PATH = "models/yolo/yolov8n.pt"
REMOTE_PLATE_MODEL_URL = (
    "https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt"
)

class PlateDetector:

    def __init__(self, model_path=None, enabled=True, mode=None, enable_gpu=True, device=None):
        # Determine mode: "none" (1), "vehicle" (2), or "plate" (3)
        if mode is not None:
            mode_str = str(mode).lower().strip()
            if mode_str in ("2", "vehicle"):
                self.mode = "vehicle"
            elif mode_str in ("3", "plate"):
                self.mode = "plate"
            elif mode_str in ("1", "none"):
                self.mode = "none"
            else:
                self.mode = mode_str
        elif not enabled:
            self.mode = "none"
        elif model_path:
            if "yolov8n" in str(model_path).lower():
                self.mode = "vehicle"
            else:
                self.mode = "plate"
        else:
            self.mode = "plate" if enabled else "none"

        self.enabled = bool(enabled and self.mode != "none")
        self.model_path = model_path
        self.enable_gpu = bool(enable_gpu)
        self.device = device or get_torch_device(enable_gpu=self.enable_gpu)
        self.use_yolo = False
        self.model = None
        self.is_plate_model = (self.mode == "plate")
        self.plate_classes = []
        self.vehicle_classes = []
        self.cascade = None

        if self.enabled:
            self.load_model(model_path)
        else:
            logger.info("Blurring is disabled; model will not be loaded.")

    def load_model(self, model_path=None):
        """
        Loads the selected model based on mode:
        - "vehicle": loads yolov8n.pt ONLY.
        - "plate": loads license_plate_detector.pt ONLY (with Haar cascade fallback if YOLO unavailable).
        - "none": loads nothing.
        """
        if model_path is not None:
            self.enabled = True
            self.model_path = model_path
            if "yolov8n" in str(model_path).lower():
                self.mode = "vehicle"
                self.is_plate_model = False
            else:
                self.mode = "plate"
                self.is_plate_model = True

        if not self.enabled or self.mode == "none":
            logger.info("Blurring is disabled; model will not be loaded.")
            return

        path_to_resolve = model_path if model_path is not None else self.model_path
        resolved_model_path = self._resolve_model_path(path_to_resolve)

        if HAS_YOLO and resolved_model_path:
            try:
                os.makedirs(os.path.dirname(resolved_model_path), exist_ok=True)
                self.model = YOLO(resolved_model_path)
                self.use_yolo = True
                self._configure_model_classes()
                logger.info(
                    f"YOLO model loaded from {resolved_model_path} "
                    f"(mode={self.mode}, is_plate_model={self.is_plate_model})"
                )
            except Exception as e:
                logger.warning(f"Failed to load YOLO model: {e}. Falling back to secondary detection methods.")

        if not self.use_yolo and self.mode == "plate":
            self._init_cascade()

    def _resolve_model_path(self, model_path=None):
        """
        Resolves the appropriate model path for the current mode:
        - Mode 'vehicle': resolves exclusively to FALLBACK_COCO_MODEL_PATH (yolov8n.pt).
        - Mode 'plate': resolves exclusively to dedicated license plate detector.
        Checks current working directory as well as the project root directory.
        """
        root = get_project_root()
        if model_path:
            p = Path(os.path.expanduser(str(model_path)))
            if p.exists():
                return str(p)
            if (root / model_path).exists():
                return str(root / model_path)
            return str(model_path)

        if self.mode == "vehicle":
            candidates = [
                FALLBACK_COCO_MODEL_PATH,
                str(root / FALLBACK_COCO_MODEL_PATH),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    return cand
            return FALLBACK_COCO_MODEL_PATH

        if self.mode == "plate":
            candidates = [
                DEFAULT_PLATE_MODEL_PATH,
                str(root / DEFAULT_PLATE_MODEL_PATH),
                "models/yolo/plate.pt",
                str(root / "models/yolo/plate.pt"),
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    return candidate

            # Attempt to auto-download dedicated license plate model
            target_path = root / DEFAULT_PLATE_MODEL_PATH
            try:
                os.makedirs(os.path.dirname(str(target_path)), exist_ok=True)
                logger.info(f"Downloading license plate detection model to {target_path}...")
                req = urllib.request.Request(
                    REMOTE_PLATE_MODEL_URL,
                    headers={"User-Agent": "Mozilla/5.0"}
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                with open(target_path, "wb") as f:
                    f.write(data)
                logger.info("License plate detection model downloaded successfully.")
                return str(target_path)
            except Exception as e:
                logger.warning(f"Failed to auto-download license plate model: {e}.")
                return DEFAULT_PLATE_MODEL_PATH

        return None

    def _configure_model_classes(self):
        """
        Inspects model classes to configure plate or vehicle detection classes.
        """
        if not self.model or not hasattr(self.model, "names") or not self.model.names:
            self.is_plate_model = (self.mode == "plate")
            return

        names = self.model.names
        plate_keywords = ("plate", "license", "licence")
        vehicle_keywords = ("car", "truck", "bus", "motorcycle", "vehicle")

        self.plate_classes = [
            cls_id for cls_id, name in names.items()
            if any(kw in str(name).lower() for kw in plate_keywords)
        ]

        self.vehicle_classes = [
            cls_id for cls_id, name in names.items()
            if any(kw in str(name).lower() for kw in vehicle_keywords)
        ]

        if self.mode == "plate":
            self.is_plate_model = True
            if not self.plate_classes and len(names) == 1:
                self.plate_classes = list(names.keys())
        elif self.mode == "vehicle":
            self.is_plate_model = False
        else:
            if self.plate_classes:
                self.is_plate_model = True
            elif len(names) == 1 and not self.vehicle_classes:
                self.is_plate_model = True
                self.plate_classes = list(names.keys())
            else:
                self.is_plate_model = False

    def _init_cascade(self):
        # Fallback to OpenCV Haar Cascade for Russian plates if available
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
            try:
                self.cascade = cv2.CascadeClassifier(cascade_path)
                if self.cascade.empty():
                    logger.error("Failed to load Haar Cascade for plate detection.")
                    self.cascade = None
            except Exception as e:
                logger.warning(f"Error initializing Haar Cascade: {e}")
                self.cascade = None
        else:
            logger.warning("cv2.CascadeClassifier is not available in the installed OpenCV version. Plate blurring will be bypassed.")
            self.cascade = None

    def blur_plates(self, frame):
        """
        Detects and blurs vehicles or license plates in the given frame depending on self.mode.
        Bypasses processing if blurring is disabled.
        """
        if not self.enabled or self.mode == "none":
            return frame

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame

        plates_detected = False

        if self.use_yolo and self.model:
            try:
                try:
                    results = self.model(frame, verbose=False, device=self.device)
                except Exception as dev_err:
                    if self.device != "cpu":
                        logger.warning(
                            f"YOLO inference on device '{self.device}' failed: {dev_err}. "
                            f"Falling back to CPU."
                        )
                        self.device = "cpu"
                        results = self.model(frame, verbose=False, device="cpu")
                    else:
                        raise dev_err

                for r in results:
                    boxes = r.boxes
                    if boxes is None or len(boxes) == 0:
                        continue

                    if self.mode == "vehicle":
                        # Mode 2: Blur vehicle (use yolov8n)
                        for box in boxes:
                            cls_id = int(box.cls[0]) if box.cls is not None else 0
                            conf = float(box.conf[0]) if box.conf is not None else 1.0
                            if conf < 0.25:
                                continue
                            if not self.vehicle_classes or cls_id in self.vehicle_classes:
                                vx1, vy1, vx2, vy2 = map(int, box.xyxy[0])
                                h, w = frame.shape[:2]
                                vx1, vy1 = max(0, vx1), max(0, vy1)
                                vx2, vy2 = min(w, vx2), min(h, vy2)
                                if vx2 > vx1 and vy2 > vy1:
                                    self._apply_blur(frame, vx1, vy1, vx2, vy2)
                    elif self.mode == "plate":
                        # Mode 3: Blur number plate (use license_plate_detector)
                        for box in boxes:
                            cls_id = int(box.cls[0]) if box.cls is not None else 0
                            conf = float(box.conf[0]) if box.conf is not None else 1.0
                            if conf < 0.25:
                                continue
                            if not self.plate_classes or cls_id in self.plate_classes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                h, w = frame.shape[:2]
                                x1, y1 = max(0, x1), max(0, y1)
                                x2, y2 = min(w, x2), min(h, y2)
                                if x2 > x1 and y2 > y1:
                                    self._apply_blur(frame, x1, y1, x2, y2)
                                    plates_detected = True
            except Exception as e:
                logger.warning(f"Error during YOLO blur detection: {e}")

        # Secondary fallback: Haar Cascade if in plate mode and YOLO didn't detect plates
        if self.mode == "plate" and not plates_detected and self.cascade:
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                plates = self.cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )
                for (x, y, w, h) in plates:
                    self._apply_blur(frame, x, y, x + w, y + h)
            except Exception as e:
                logger.warning(f"Haar Cascade detection error: {e}")

        return frame

    def blur(self, frame):
        """Convenience alias for blur_plates."""
        return self.blur_plates(frame)

    def _locate_plates_in_vehicle_roi(self, vehicle_roi):
        """
        Locates license plate region(s) within a vehicle ROI using classical ALPR techniques
        (gradient analysis, morphological operations, aspect ratio and area filtering).
        Returns coordinates [(px1, py1, px2, py2), ...] relative to vehicle_roi.
        """
        vh, vw = vehicle_roi.shape[:2]
        if vh < 25 or vw < 25:
            return []

        # Plates are typically located in the lower 60% of the vehicle
        start_y = int(vh * 0.40)
        roi = vehicle_roi[start_y:, :]
        roi_h, roi_w = roi.shape[:2]
        if roi_h < 15 or roi_w < 20:
            return []

        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            # Bilateral filter reduces noise while preserving vertical edges of plate characters
            filtered = cv2.bilateralFilter(gray, 9, 75, 75)
            # Sobel horizontal gradient to emphasize vertical text edges
            grad_x = cv2.Sobel(filtered, cv2.CV_16S, 1, 0, ksize=3)
            grad_x = cv2.convertScaleAbs(grad_x)
            # Gaussian blur and Otsu thresholding
            blurred = cv2.GaussianBlur(grad_x, (5, 5), 0)
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Morphological close to bridge license plate characters into a single rectangular block
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
            closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            # Find candidate contours
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            candidates = []
            vehicle_area = vh * vw
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                aspect_ratio = float(w) / max(h, 1)
                area = w * h
                # License plates typically have aspect ratio 1.8 to 6.0 and reasonable proportion of vehicle
                if 1.8 <= aspect_ratio <= 6.0 and 0.003 * vehicle_area <= area <= 0.25 * vehicle_area:
                    # Margin padding
                    px1 = max(0, x - 2)
                    py1 = max(0, start_y + y - 2)
                    px2 = min(vw, x + w + 2)
                    py2 = min(vh, start_y + y + h + 2)
                    candidates.append((px1, py1, px2, py2))

            return candidates
        except Exception:
            return []

    def _apply_blur(self, frame, x1, y1, x2, y2):
        try:
            h, w = frame.shape[:2]
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(0, min(int(x2), w))
            y2 = max(0, min(int(y2), h))

            if x2 <= x1 or y2 <= y1:
                return

            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                roi_h, roi_w = roi.shape[:2]
                kw = max(3, (roi_w // 3) * 2 + 1)
                kh = max(3, (roi_h // 3) * 2 + 1)
                kw = min(kw, 51)
                kh = min(kh, 51)
                blurred_roi = cv2.GaussianBlur(roi, (kw, kh), 0)
                frame[y1:y2, x1:x2] = blurred_roi
        except Exception:
            pass
