"""Download the MediaPipe hand landmarker model into models/ (run once)."""

import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"


def main():
    if MODEL_PATH.exists():
        print(f"Model already downloaded: {MODEL_PATH}")
        return

    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Download under a temporary name, so an interrupted download
    # is not mistaken for a finished model on the next run.
    partial = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, partial)
    partial.replace(MODEL_PATH)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
