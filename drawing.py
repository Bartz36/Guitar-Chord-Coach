"""Overlay drawing with plain OpenCV."""

import cv2
from mediapipe.tasks.python import vision

# Pairs of landmark indices that are joined by a "bone".
CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
FINGERTIPS = {4, 8, 12, 16, 20}

# Colors are BGR.
GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


def draw_hand(frame, hand):
    # OpenCV needs whole-number pixel coordinates.
    points = [(round(x), round(y)) for x, y in hand.points]

    for connection in CONNECTIONS:
        cv2.line(frame, points[connection.start], points[connection.end], GREEN, 2)

    for index, point in enumerate(points):
        if index in FINGERTIPS:
            cv2.circle(frame, point, 6, YELLOW, -1)
        else:
            cv2.circle(frame, point, 3, RED, -1)

    # Point 0 is the wrist.
    draw_text(frame, f"{hand.label} {hand.score:.2f}", points[0])


def draw_text(frame, text, position):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
