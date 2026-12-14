"""
Optional: generate FAKE hand data so you can test train.py before recording.
Do NOT use these results on the poster - only real recordings count.

    python make_fake_data.py      # writes data/fake_landmarks.csv
    python train.py --data data/fake_landmarks.csv
"""
import csv
import os

import numpy as np

from hand import GESTURES, csv_header

rng = np.random.default_rng(1)
MCP = {"index": (5, [-0.30, 0.95]), "middle": (9, [0.0, 1.0]),
       "ring": (13, [0.27, 0.93]), "pinky": (17, [0.50, 0.80])}
ORDER = ["thumb", "index", "middle", "ring", "pinky"]


def make_hand(n_up, palm_scale):
    """Simple 2.5D right hand, y up, wrist at origin, palm length ~1."""
    H = np.zeros((21, 3))
    up = set(ORDER[1:1 + n_up]) if n_up < 5 else set(ORDER)
    H[1] = [-0.30, 0.25, 0]
    H[2] = [-0.50, 0.45, 0]
    if "thumb" in up:
        H[3], H[4] = [-0.72, 0.62, 0], [-0.95, 0.75, 0]
    else:
        H[3], H[4] = [-0.35, 0.55, -0.1], [-0.15, 0.60, -0.15]
    for name, (i, xy) in MCP.items():
        base = np.array([xy[0], xy[1], 0]) * palm_scale
        H[i] = base
        if name in up:
            H[i + 1], H[i + 2], H[i + 3] = base + [0, .40, 0], base + [0, .65, 0], base + [0, .85, 0]
        else:
            H[i + 1] = base + [0, .30, -.10]
            H[i + 2] = H[i + 1] + [0, -.15, -.15]
            H[i + 3] = H[i + 2] + [0, -.15, .05]
    return H


def to_camera(H):
    """Random rotation, size and position, then into image coords (y down)."""
    a = np.radians(rng.uniform(-40, 40))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    H = (H + rng.normal(0, 0.03, H.shape)) @ R.T * rng.uniform(80, 200)
    H[:, 1] *= -1
    return H + [rng.uniform(150, 500), rng.uniform(250, 450), 0]


os.makedirs("data", exist_ok=True)
with open("data/fake_landmarks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(csv_header())
    for person, scale in [("fake_a", 1.0), ("fake_b", 1.1)]:
        for n_up, g in enumerate(GESTURES):
            for _ in range(200):
                P = to_camera(make_hand(n_up, scale))
                w.writerow([person, g, "Right"] + [f"{v:.3f}" for v in P.reshape(-1)])
print("Wrote data/fake_landmarks.csv")
