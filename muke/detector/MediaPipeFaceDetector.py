from mediapipe.tasks.python import vision

from muke.detector.MediaPiperBaseDetector import MediaPipeBaseDetector


class MediaPipeFaceDetector(MediaPipeBaseDetector):
    def create_model(self) -> vision.FaceLandmarker:
        path = self._get_model_path("face_landmarker", "face_landmarker")
        return vision.FaceLandmarker.create_from_model_path(path)

    def get_landmarks(self, results):
        if not results.face_landmarks:
            raise RuntimeError("No faces detected on rendering. Please check the render options.")

        return results.face_landmarks[0][:468]  # Preserve the original Face Mesh indices without iris landmarks.
