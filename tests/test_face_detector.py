import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import cv2

from processing.face_detector import FaceDetector, _FaceTrack, _compute_iou


class TestFaceDetector(unittest.TestCase):
    def test_default_initialization(self):
        detector = FaceDetector()
        self.assertTrue(detector.enabled)
        self.assertIsNotNone(detector.model)

    def test_lazy_loading_disabled_state(self):
        with patch.object(FaceDetector, "_resolve_model_path") as mock_resolve:
            detector = FaceDetector(enabled=False)
            self.assertFalse(detector.enabled)
            self.assertIsNone(detector.model)
            mock_resolve.assert_not_called()

        frame = np.ones((100, 100, 3), dtype=np.uint8) * 150
        result = detector.blur_faces(frame)
        self.assertTrue(np.array_equal(frame, result))

    def test_load_classmethod(self):
        detector = FaceDetector.load()
        self.assertTrue(detector.enabled)
        self.assertIsNotNone(detector.model)

    def test_explicit_load_model_when_initially_disabled(self):
        detector = FaceDetector(enabled=False)
        self.assertIsNone(detector.model)
        detector.load_model()
        self.assertTrue(detector.enabled)
        self.assertIsNotNone(detector.model)

    def test_empty_and_invalid_inputs(self):
        detector = FaceDetector()
        self.assertIsNone(detector.blur_faces(None))

        empty = np.array([])
        self.assertEqual(detector.blur_faces(empty).size, 0)

        zero_sized = np.zeros((0, 0, 3), dtype=np.uint8)
        self.assertEqual(detector.blur_faces(zero_sized).shape, (0, 0, 3))

    def test_blur_only_face_region_and_preserves_rest_of_frame(self):
        """
        Empirically verifies that blurring affects ONLY the face region,
        leaving the surrounding frame content completely untouched.
        """
        detector = FaceDetector(enabled=True)
        # Create a frame with distinct background texture
        frame = np.ones((500, 500, 3), dtype=np.uint8) * 75
        cv2.putText(frame, "BACKGROUND UNTOUCHED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 100, 50), 2)

        # Region outside face to verify preservation
        bg_region_before = frame[50:150, 50:450].copy()

        # Simulated face bounding box: x=200, y=200, w=100, h=100 with non-uniform texture
        cv2.putText(frame, "FACE TEXTURE", (205, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        face_roi_before = frame[210:290, 210:290].copy()

        # Mock detect_faces to return our face box
        with patch.object(detector, "detect_faces", return_value=[(200, 200, 100, 100)]):
            blurred_frame = detector.blur_faces(frame)

        # Background region outside face MUST remain strictly untouched
        bg_region_after = blurred_frame[50:150, 50:450]
        self.assertTrue(
            np.array_equal(bg_region_before, bg_region_after),
            "Background outside the face region was modified! Only face should be blurred."
        )

        # Face ROI must be blurred (values changed)
        face_roi_after = blurred_frame[210:290, 210:290]
        self.assertFalse(
            np.array_equal(face_roi_before, face_roi_after),
            "Face region was not blurred."
        )

    def test_multiple_faces_in_single_frame(self):
        """Verifies multiple faces in a single frame are all blurred."""
        detector = FaceDetector(enabled=True)
        frame = np.ones((600, 800, 3), dtype=np.uint8) * 90

        # Draw two simulated faces with distinct textures
        cv2.circle(frame, (200, 200), 40, (255, 200, 150), -1)
        cv2.putText(frame, "F1", (185, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.circle(frame, (600, 200), 40, (255, 200, 150), -1)
        cv2.putText(frame, "F2", (585, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        face1_before = frame[160:240, 160:240].copy()
        face2_before = frame[160:240, 560:640].copy()
        unrelated_before = frame[400:500, 400:500].copy()

        mock_boxes = [(150, 150, 100, 100), (550, 150, 100, 100)]
        with patch.object(detector, "detect_faces", return_value=mock_boxes):
            blurred_frame = detector.blur_faces(frame)

        # Both faces must be blurred
        face1_after = blurred_frame[160:240, 160:240]
        face2_after = blurred_frame[160:240, 560:640]
        self.assertFalse(np.array_equal(face1_before, face1_after), "Face 1 was not blurred.")
        self.assertFalse(np.array_equal(face2_before, face2_after), "Face 2 was not blurred.")

        # Center/bottom background remains untouched
        unrelated_after = blurred_frame[400:500, 400:500]
        self.assertTrue(np.array_equal(unrelated_before, unrelated_after))

    def test_face_tracking_between_frames(self):
        """Verifies tracking associates detections across frames and predicts positions."""
        detector = FaceDetector(enabled=True, detect_interval=2, max_disappeared=3)

        frame1 = np.zeros((400, 400, 3), dtype=np.uint8)
        frame2 = np.zeros((400, 400, 3), dtype=np.uint8)
        frame3 = np.zeros((400, 400, 3), dtype=np.uint8)

        # Frame 1: Detection runs, track 1 created
        with patch.object(detector, "detect_faces", return_value=[(100, 100, 50, 50)]):
            detector.blur_faces(frame1)

        self.assertEqual(len(detector.tracks), 1)
        track_id = list(detector.tracks.keys())[0]
        self.assertEqual(detector.tracks[track_id].hits, 1)

        # Frame 2: detect_interval=2, so detection is skipped, tracking predicts
        with patch.object(detector, "detect_faces") as mock_detect:
            detector.blur_faces(frame2)
            mock_detect.assert_not_called()

        self.assertIn(track_id, detector.tracks)
        self.assertEqual(detector.tracks[track_id].disappeared, 1)

        # Frame 3: Detection runs again, matches track 1 with moved box
        with patch.object(detector, "detect_faces", return_value=[(105, 105, 50, 50)]):
            detector.blur_faces(frame3)

        self.assertIn(track_id, detector.tracks)
        self.assertEqual(detector.tracks[track_id].hits, 2)
        self.assertEqual(detector.tracks[track_id].disappeared, 0)

    def test_reset_tracking(self):
        detector = FaceDetector(enabled=True)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)

        with patch.object(detector, "detect_faces", return_value=[(50, 50, 40, 40)]):
            detector.blur_faces(frame)

        self.assertEqual(len(detector.tracks), 1)
        detector.reset_tracking()
        self.assertEqual(len(detector.tracks), 0)
        self.assertEqual(detector._frame_count, 0)

    def test_compute_iou(self):
        box1 = (0, 0, 10, 10)
        box2 = (0, 0, 10, 10)
        self.assertAlmostEqual(_compute_iou(box1, box2), 1.0)

        box3 = (20, 20, 10, 10)
        self.assertAlmostEqual(_compute_iou(box1, box3), 0.0)

        box4 = (5, 0, 10, 10)
        # Intersection is (5,0) to (10,10): 5 * 10 = 50. Union is 100 + 100 - 50 = 150. IoU = 50/150 = 1/3
        self.assertAlmostEqual(_compute_iou(box1, box4), 50 / 150)


if __name__ == "__main__":
    unittest.main()
