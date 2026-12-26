"""Thin wrapper around MediaPipe's HandLandmarker."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from download_model import MODEL_PATH


@dataclass
class Hand:
    label: str  # "Left" or "Right", as reported by MediaPipe
    score: float  # confidence in that label, 0 to 1
    points: list  # 21 (x, y) tuples in pixels


class HandTracker:
    def __init__(self, max_hands=2):
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model missing. Run: python download_model.py")

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            # VIDEO mode tracks hands from one frame to the next and returns
            # the result directly from the call (no callbacks).
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms):
        """Find hands in a BGR frame.

        timestamp_ms must be larger on every call (a VIDEO mode requirement).
        """
        # OpenCV stores pixels as BGR, MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        height, width = frame.shape[:2]
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            # Landmarks come back as fractions of the image size.
            points = [(p.x * width, p.y * height) for p in landmarks]
            best = handedness[0]
            hands.append(Hand(best.category_name, best.score, points))
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
