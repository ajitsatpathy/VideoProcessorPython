import os
import ssl
import urllib.request
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import numpy as np
import cv2

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from utils.logger import logger
from utils.platform_utils import (
    get_project_root,
    get_opencv_dnn_backend_target,
    is_macos,
)

DEFAULT_FACE_MODEL_PATH = "models/face_detection/face_detection_yunet_2023mar.onnx"
REMOTE_FACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes (x, y, w, h)."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y_b = min(box_a[1] + box_a[3], box_b[1] + box_b[3])

    inter_w = max(0, x_b - x_a)
    inter_h = max(0, y_b - y_a)
    inter_area = inter_w * inter_h

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class _FaceTrack:
    """Represents an active face track across sequential video frames."""

    def __init__(self, track_id: int, box: Tuple[int, int, int, int], score: float = 1.0):
        self.track_id: int = track_id
        self.box: List[int] = list(box)
        self.score: float = score
        self.disappeared: int = 0
        self.hits: int = 1
        self.velocity: List[float] = [0.0, 0.0, 0.0, 0.0]

    def update(self, new_box: Tuple[int, int, int, int], score: float, alpha: float = 0.7) -> None:
        """Updates the track with a new matched detection, applying smoothing and velocity update."""
        vx = new_box[0] - self.box[0]
        vy = new_box[1] - self.box[1]
        vw = new_box[2] - self.box[2]
        vh = new_box[3] - self.box[3]

        self.velocity = [
            0.5 * self.velocity[0] + 0.5 * vx,
            0.5 * self.velocity[1] + 0.5 * vy,
            0.5 * self.velocity[2] + 0.5 * vw,
            0.5 * self.velocity[3] + 0.5 * vh,
        ]

        self.box = [
            int(alpha * new_box[0] + (1.0 - alpha) * (self.box[0] + self.velocity[0])),
            int(alpha * new_box[1] + (1.0 - alpha) * (self.box[1] + self.velocity[1])),
            int(alpha * new_box[2] + (1.0 - alpha) * (self.box[2] + self.velocity[2])),
            int(alpha * new_box[3] + (1.0 - alpha) * (self.box[3] + self.velocity[3])),
        ]
        self.score = score
        self.disappeared = 0
        self.hits += 1

    def predict(self) -> None:
        """Advances track position using estimated velocity during missing detections."""
        self.box = [
            int(self.box[0] + self.velocity[0]),
            int(self.box[1] + self.velocity[1]),
            int(self.box[2] + self.velocity[2]),
            int(self.box[3] + self.velocity[3]),
        ]
        self.disappeared += 1


class FaceDetector:
    """
    Dedicated Human Face Detection and Blurring module.
    Utilizes OpenCV YuNet Face Detector with lazy loading, multi-face detection,
    inter-frame tracking, and selective ROI Gaussian blurring.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        enabled: bool = True,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        detect_interval: int = 1,
        max_disappeared: int = 5,
        enable_gpu: bool = True,
    ):
        self.enabled: bool = enabled
        self.model_path: Optional[str] = model_path
        self.score_threshold: float = score_threshold
        self.nms_threshold: float = nms_threshold
        self.detect_interval: int = max(1, detect_interval)
        self.max_disappeared: int = max_disappeared
        self.enable_gpu: bool = enable_gpu

        self.model = None
        self._input_size: Tuple[int, int] = (320, 320)
        self.tracks: Dict[int, _FaceTrack] = {}
        self._next_track_id: int = 1
        self._frame_count: int = 0

        if self.enabled:
            self.load_model(model_path)
        else:
            logger.info("Face blur disabled; model will not be loaded.")

    @classmethod
    def load(cls, model_path: Optional[str] = None, **kwargs) -> "FaceDetector":
        """Factory method to instantiate and load the FaceDetector."""
        return cls(model_path=model_path, enabled=True, **kwargs)

    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        Loads the YuNet face detection model lazily.
        Resolves model file path or downloads if absent.
        Configures backend for GPU if available.
        """
        if model_path is not None:
            self.model_path = model_path
        self.enabled = True

        logger.info("Loading face detection model")
        resolved_path = self._resolve_model_path(self.model_path)

        if not resolved_path or not os.path.exists(resolved_path):
            logger.warning(f"Face detection model path could not be resolved: {resolved_path}")
            return

        try:
            backend_id, target_id = get_opencv_dnn_backend_target(self.enable_gpu)
            if backend_id == cv2.dnn.DNN_BACKEND_CUDA:
                logger.info("Configured FaceDetectorYN with CUDA backend for GPU acceleration.")
            elif is_macos():
                logger.info("Configured FaceDetectorYN with OpenCV CPU backend (Apple Accelerate SIMD optimized).")
            else:
                logger.info("Configured FaceDetectorYN with OpenCV backend.")

            if hasattr(cv2, "FaceDetectorYN"):
                self.model = cv2.FaceDetectorYN.create(
                    model=str(resolved_path),
                    config="",
                    input_size=self._input_size,
                    score_threshold=self.score_threshold,
                    nms_threshold=self.nms_threshold,
                    top_k=5000,
                    backend_id=backend_id,
                    target_id=target_id,
                )
                logger.info(f"Face detection model loaded from {resolved_path}")
            else:
                logger.warning("cv2.FaceDetectorYN is not available in the installed OpenCV version.")
        except Exception as e:
            logger.warning(f"Failed to initialize FaceDetectorYN model: {e}")
            self.model = None

    def _resolve_model_path(self, model_path: Optional[str] = None) -> Optional[str]:
        """Resolves local model file path, downloading if missing."""
        root = get_project_root()
        if model_path:
            p = Path(os.path.expanduser(str(model_path)))
            if p.exists():
                return str(p)
            if (root / model_path).exists():
                return str(root / model_path)
            return str(model_path)

        candidates = [
            DEFAULT_FACE_MODEL_PATH,
            str(root / DEFAULT_FACE_MODEL_PATH),
            "models/face_detection/face_detection_yunet.onnx",
            str(root / "models/face_detection/face_detection_yunet.onnx"),
        ]

        for candidate in candidates:
            if os.path.exists(str(candidate)):
                return str(candidate)

        # Attempt auto-download
        target_path = root / DEFAULT_FACE_MODEL_PATH
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Downloading face detection model to {target_path}...")
            req = urllib.request.Request(
                REMOTE_FACE_MODEL_URL,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            ssl_context = None
            try:
                ssl_context = ssl.create_default_context()
            except Exception:
                pass

            try:
                with urllib.request.urlopen(req, timeout=20, context=ssl_context) as resp:
                    data = resp.read()
            except urllib.error.URLError:
                insecure_ctx = ssl._create_unverified_context()
                with urllib.request.urlopen(req, timeout=20, context=insecure_ctx) as resp:
                    data = resp.read()

            with open(target_path, "wb") as f:
                f.write(data)
            logger.info("Face detection model downloaded successfully.")
            return str(target_path)
        except Exception as e:
            logger.warning(f"Failed to auto-download face detection model: {e}")
            return str(target_path) if target_path.exists() else None

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects human faces in the given frame.
        Returns a list of bounding boxes as (x, y, w, h).
        """
        if not self.enabled or self.model is None or frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return []

        try:
            if self._input_size != (w, h):
                self._input_size = (w, h)
                self.model.setInputSize((w, h))

            _, faces = self.model.detect(frame)
            if faces is None or len(faces) == 0:
                return []

            results = []
            for face in faces:
                x = int(face[0])
                y = int(face[1])
                bw = int(face[2])
                bh = int(face[3])
                # Ensure non-negative dimensions
                if bw > 0 and bh > 0:
                    results.append((x, y, bw, bh))

            return results
        except Exception as e:
            logger.warning(f"Error during face detection: {e}")
            return []

    def track_faces(
        self,
        frame: Optional[np.ndarray] = None,
        detections: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Updates face tracks across sequential frames using IoU matching and motion estimation.
        Returns active tracked bounding boxes as (x, y, w, h).
        """
        if detections is not None:
            prior_track_ids = set(self.tracks.keys())
            matched_track_ids = set()
            matched_det_indices = set()

            track_items = list(self.tracks.items())
            if track_items and detections:
                iou_matrix = []
                for _, track in track_items:
                    row = [_compute_iou(tuple(track.box), det) for det in detections]
                    iou_matrix.append(row)

                # Greedy matching based on maximum IoU (threshold >= 0.2)
                pairs = []
                for t_idx, row in enumerate(iou_matrix):
                    for d_idx, iou_val in enumerate(row):
                        if iou_val >= 0.2:
                            pairs.append((iou_val, t_idx, d_idx))
                pairs.sort(key=lambda p: p[0], reverse=True)

                for _, t_idx, d_idx in pairs:
                    t_id = track_items[t_idx][0]
                    if t_id not in matched_track_ids and d_idx not in matched_det_indices:
                        matched_track_ids.add(t_id)
                        matched_det_indices.add(d_idx)
                        self.tracks[t_id].update(detections[d_idx], score=1.0)

            # Create new tracks for unmatched detections
            for d_idx, det in enumerate(detections):
                if d_idx not in matched_det_indices:
                    new_id = self._next_track_id
                    self._next_track_id += 1
                    self.tracks[new_id] = _FaceTrack(new_id, det, score=1.0)

            # Advance unmatched tracks that existed prior to this frame
            unmatched_prior_track_ids = prior_track_ids - matched_track_ids
            disappeared_to_remove = []
            for t_id in unmatched_prior_track_ids:
                if t_id in self.tracks:
                    track = self.tracks[t_id]
                    track.predict()
                    if track.disappeared > self.max_disappeared:
                        disappeared_to_remove.append(t_id)

            for t_id in disappeared_to_remove:
                del self.tracks[t_id]
        else:
            # Tracking-only step (predict positions)
            disappeared_to_remove = []
            for t_id, track in self.tracks.items():
                track.predict()
                if track.disappeared > self.max_disappeared:
                    disappeared_to_remove.append(t_id)

            for t_id in disappeared_to_remove:
                del self.tracks[t_id]

        return [tuple(track.box) for track in self.tracks.values()]

    def reset_tracking(self) -> None:
        """Resets active tracks between different video files."""
        self.tracks.clear()
        self._next_track_id = 1
        self._frame_count = 0

    def blur_faces(self, frame: np.ndarray) -> np.ndarray:
        """
        Detects, tracks, and blurs human faces in the given frame.
        Leaves all other regions of the frame untouched.
        Returns the processed frame.
        """
        if not self.enabled or frame is None or frame.size == 0:
            return frame

        self._frame_count += 1
        should_detect = ((self._frame_count - 1) % self.detect_interval == 0) or len(self.tracks) == 0

        if should_detect:
            detections = self.detect_faces(frame)
            tracked_boxes = self.track_faces(frame, detections=detections)
        else:
            tracked_boxes = self.track_faces(frame, detections=None)

        for box in tracked_boxes:
            self._apply_blur(frame, box)

        return frame

    def _apply_blur(self, frame: np.ndarray, box: Tuple[int, int, int, int]) -> None:
        """
        Applies selective Gaussian blurring exclusively to the face bounding box ROI.
        Surrounding frame content is strictly preserved.
        """
        try:
            h, w = frame.shape[:2]
            x, y, bw, bh = box

            if bw <= 0 or bh <= 0:
                return

            # Include a slight margin (8%) around the detected face
            pad_x = int(bw * 0.08)
            pad_y = int(bh * 0.08)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)

            if x2 <= x1 or y2 <= y1:
                return

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return

            # Kernel size proportional to face ROI dimensions
            kw = int((x2 - x1) / 3) | 1
            kh = int((y2 - y1) / 3) | 1
            kw = max(15, kw)
            kh = max(15, kh)

            blurred_roi = cv2.GaussianBlur(roi, (kw, kh), 0)
            frame[y1:y2, x1:x2] = blurred_roi
        except Exception as e:
            logger.warning(f"Error applying face blur: {e}")
