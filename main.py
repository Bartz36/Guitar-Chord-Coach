"""Show the webcam with live hand landmarks. Press q to quit.

Run with --snapshots to also save a few frames to snapshots/ while you play.
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2

from drawing import draw_hand, draw_text
from hand_tracker import HandTracker

CAMERA_INDEX = 0  # 0 is the built-in webcam; try 1 for an external one
WINDOW = "Guitar Chord Coach"
# Requested resolution. A camera that can't do it picks another size.
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR_VIEW = True  # show the video like a selfie preview

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
SNAPSHOT_COUNT = 12
SNAPSHOT_DELAY = 8  # seconds before the first one, to get into position
SNAPSHOT_INTERVAL = 4  # seconds between the rest


def mirror(frame, hands):
    """Flip the image and the landmarks left to right.

    This happens after detection, so the model still sees the raw frame and
    its Left/Right labels stay correct. Flipping before drawing keeps the
    text readable.
    """
    width = frame.shape[1]
    flipped = [
        replace(hand, points=[(width - 1 - x, y) for x, y in hand.points])
        for hand in hands
    ]
    return cv2.flip(frame, 1), flipped


def main():
    snapshots = "--snapshots" in sys.argv
    if snapshots:
        SNAPSHOT_DIR.mkdir(exist_ok=True)
    saved = 0

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {width}x{height}")

    try:
        with HandTracker() as tracker:
            start = previous = time.perf_counter()
            next_snapshot = start + SNAPSHOT_DELAY
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera stopped returning frames.")
                    break

                now = time.perf_counter()
                hands = tracker.detect(frame, int((now - start) * 1000))
                if MIRROR_VIEW:
                    frame, hands = mirror(frame, hands)
                for hand in hands:
                    draw_hand(frame, hand)

                fps = 1 / max(now - previous, 1e-6)
                previous = now
                draw_text(frame, f"FPS {fps:.0f}", (10, 30))

                if snapshots and saved < SNAPSHOT_COUNT and now >= next_snapshot:
                    saved += 1
                    next_snapshot = now + SNAPSHOT_INTERVAL
                    cv2.imwrite(str(SNAPSHOT_DIR / f"snapshot_{saved}.png"), frame)
                    print(f"Saved snapshot {saved}/{SNAPSHOT_COUNT}")

                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Release the camera even if something above raised an error.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
