from mediapipe.tasks.python import vision

from muke.detector.MediaPiperBaseDetector import MediaPipeBaseDetector


class MediaPipePoseDetector(MediaPipeBaseDetector):
    def create_model(self) -> vision.PoseLandmarker:
        path = self._get_model_path("pose_landmarker", "pose_landmarker_full")
        return vision.PoseLandmarker.create_from_model_path(path)

    def get_landmarks(self, results):
        if not results.pose_landmarks:
            raise RuntimeError("No pose detected on rendering. Please check the render options.")

        return results.pose_landmarks[0]
