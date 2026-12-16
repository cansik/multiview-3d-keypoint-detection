from unittest import TestCase
from unittest.mock import patch

import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark

from muke.detector.MediaPipeFaceDetector import MediaPipeFaceDetector
from muke.detector.MediaPipePoseDetector import MediaPipePoseDetector


class MediaPipeDetectorTest(TestCase):
    def test_pose_landmarks(self):
        landmarks = [NormalizedLandmark(x=i / 33, y=0.5, visibility=0.0) for i in range(33)]
        with patch.object(vision.PoseLandmarker, "create_from_model_path") as create:
            model = create.return_value
            model.detect.return_value = vision.PoseLandmarkerResult([landmarks], [])
            with MediaPipePoseDetector(model_path="pose.task") as detector:
                image = np.zeros((16, 32, 3), dtype=np.uint8)
                points = detector.detect(image[:, ::2])

            create.assert_called_once_with("pose.task")
            model.close.assert_called_once()
            self.assertEqual([p.index for p in points], list(range(33)))
            self.assertEqual((points[11].x, points[11].y, points[11].confidence), (11 / 33, 0.5, 0.0))

    def test_face_mesh_indices(self):
        landmarks = [NormalizedLandmark(x=0.5, y=0.5) for _ in range(478)]
        with patch.object(vision.FaceLandmarker, "create_from_model_path") as create:
            create.return_value.detect.return_value = vision.FaceLandmarkerResult([landmarks], [], [])
            with MediaPipeFaceDetector(model_path="face.task") as detector:
                points = detector.detect(np.zeros((16, 16, 3), dtype=np.uint8))

            self.assertEqual([p.index for p in points], list(range(468)))
            self.assertEqual(points[0].confidence, 1.0)
