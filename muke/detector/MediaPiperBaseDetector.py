import os
from abc import abstractmethod
from pathlib import Path
from tempfile import TemporaryDirectory

import mediapipe as mp
import numpy as np
import requests

from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2


class MediaPipeBaseDetector(BaseDetector):
    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path is not None else None
        self.model = None

    def _get_model_path(self, task: str, name: str) -> str:
        if self.model_path is not None:
            return str(self.model_path)

        cache_dir = Path(os.getenv("MUKE_CACHE_DIR", Path.home() / ".cache" / "muke"))
        path = cache_dir / f"{name}.task"
        if not path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            url = f"https://storage.googleapis.com/mediapipe-models/{task}/{name}/float16/1/{name}.task"
            response = requests.get(url, timeout=(5, 60))
            response.raise_for_status()
            with TemporaryDirectory(dir=cache_dir) as tmp:
                download = Path(tmp) / path.name
                download.write_bytes(response.content)
                download.replace(path)

        return str(path)

    @abstractmethod
    def create_model(self):
        pass

    @abstractmethod
    def get_landmarks(self, results):
        pass

    def setup(self):
        self.model = self.create_model()

    def release(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def __enter__(self):
        self.setup()
        return self

    def __exit__(self, type, value, traceback):
        self.release()

    def detect(self, image: np.ndarray) -> list[KeyPoint2]:
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        results = self.model.detect(frame)
        landmarks = self.get_landmarks(results)

        return [
            KeyPoint2(i, landmark.x, landmark.y, landmark.visibility if landmark.visibility is not None else 1.0)
            for i, landmark in enumerate(landmarks)
        ]
