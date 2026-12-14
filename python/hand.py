"""
hand.py - shared code used by every other script.

  HandTracker    webcam frame -> 21 hand landmarks   (MediaPipe does this part; it's a
                 neural network we treat as a black box)
  normalize      translation, scaling, rotation      (linear algebra, part 1)
  finger_states  which fingers are up, via dot products (linear algebra, part 2)
"""
import os
import time
import urllib.request

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Gesture i = i fingers up. Keys 0-5 in capture.py record these labels.
GESTURES = ["fist", "one", "two", "three", "four", "five"]

# MediaPipe landmark numbers (see the hand diagram in the README)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
MIDDLE_MCP = 9
FINGERS = {            # (knuckle, middle joint, tip)
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

# Thresholds for the rule-based finger counter. Tune these with demo.py if needed.
FINGER_COS_THRESHOLD = 0.5   # cos(60 deg): finger segments point roughly the same way = straight
THUMB_DIST_THRESHOLD = 0.6   # thumb tip this far from index knuckle (in palm lengths) = thumb out


def csv_header():
    cols = ["person", "label", "handedness"]
    for i in range(21):
        cols += [f"x{i}", f"y{i}", f"z{i}"]
    return cols


class HandTracker:
    """Wraps MediaPipe's HandLandmarker (Tasks API, mediapipe >= 0.10)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not os.path.exists(MODEL_PATH):
            print("Downloading MediaPipe hand model (one time, a few MB)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ts = 0

    def detect(self, frame_bgr):
        """Return (P, handedness) or None.
        P is a 21x3 array in pixel units (x right, y down, z depth).
        Pass a mirrored (selfie-view) frame so 'Left'/'Right' labels are correct."""
        import cv2

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)   # must keep increasing
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        lm = result.hand_landmarks[0]
        # MediaPipe gives x/width and y/height; convert back to pixels so the
        # hand isn't squashed by the camera's aspect ratio.
        P = np.array([[p.x * w, p.y * h, p.z * w] for p in lm])
        handedness = result.handedness[0][0].category_name   # "Left" or "Right"
        return P, handedness

    def close(self):
        self.landmarker.close()


def draw_hand(frame, P, color=(0, 255, 0)):
    import cv2
    pts = [(int(x), int(y)) for x, y, _ in P]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


def normalize(P, handedness="Right"):
    """Raw 21x3 landmarks -> normalized 21x3 hand + tilt angle (degrees).

    After this, every hand has: wrist at the origin, palm length 1,
    and the wrist->middle-knuckle vector pointing straight up (0, 1, z).
    """
    P = np.asarray(P, dtype=float).copy()
    P[:, 1] *= -1                 # image y points down; flip so "up" is +y
    if handedness == "Left":
        P[:, 0] *= -1             # mirror left hands so they look like right hands

    # 1) Translation: move the wrist to the origin
    P = P - P[WRIST]

    # 2) Scaling: divide by palm length so hand size / camera distance don't matter
    P = P / np.linalg.norm(P[MIDDLE_MCP])

    # 3) Rotation about the z-axis so the palm points straight up.
    #    a = angle between v = wrist->middle knuckle and the +y axis.
    #    The rotation matrix R(a) maps v onto the +y axis.
    vx, vy = P[MIDDLE_MCP, 0], P[MIDDLE_MCP, 1]
    a = np.arctan2(vx, vy)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]])
    Q = P @ R.T                   # apply R to every landmark (each row)
    return Q, np.degrees(a)


def finger_states(Q):
    """Rule-based finger counter on a normalized hand. Returns (dict, count)."""
    states = {}
    for name, (mcp, pip, tip) in FINGERS.items():
        u = Q[pip] - Q[mcp]       # knuckle -> middle joint
        w = Q[tip] - Q[pip]       # middle joint -> tip
        cos = u @ w / (np.linalg.norm(u) * np.linalg.norm(w))
        states[name] = bool(cos > FINGER_COS_THRESHOLD)   # straight finger: same direction
    thumb_dist = np.linalg.norm(Q[THUMB_TIP] - Q[INDEX_MCP])
    states["thumb"] = bool(thumb_dist > THUMB_DIST_THRESHOLD)
    return states, sum(states.values())
