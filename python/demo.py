"""
Step 4 - live demo: show a gesture, hear a chord.

    python demo.py           # needs model.npz from train.py
    python demo.py --mute    # no sound (to test recognition only)

  finger count      -> chord (fist = silence)
  tilt hand > 25 deg -> swap major/minor
  hand height       -> volume (higher = louder)
  q                 -> quit
"""
import argparse
import time
from collections import Counter, deque

import cv2
import numpy as np

from hand import HandTracker, draw_hand, finger_states, normalize
from synth import ChordSynth, chord_for

TILT_DEG = 25
HOLD_SECONDS = 0.8     # keep playing this long after the hand is lost (tracking dropouts)
MIN_VOLUME = 0.25      # never fully silent while a hand is visible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.npz")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mute", action="store_true")
    args = ap.parse_args()

    m = np.load(args.model)
    mu, V, C, gestures = m["mu"], m["V"], m["C"], list(m["gestures"])

    cap = cv2.VideoCapture(args.camera)
    tracker = HandTracker()
    synth = None if args.mute else ChordSynth()
    if synth:
        synth.start()
    history = deque(maxlen=7)   # majority vote over recent frames stops flicker
    last_seen = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not available. Try --camera 1")
            break
        frame = cv2.flip(frame, 1)
        det = tracker.detect(frame)
        lines = []

        if det is not None:
            P, hand = det
            last_seen = time.time()
            draw_hand(frame, P)
            Q, tilt = normalize(P, hand)
            z = (Q.reshape(-1) - mu) @ V.T                 # project onto eigen-hands
            dist = np.sqrt(((C - z) ** 2).sum(axis=1))     # distance to each centroid
            history.append(int(dist.argmin()))
            gesture = gestures[Counter(history).most_common(1)[0][0]]

            _, rule_count = finger_states(Q)
            swap = abs(tilt) > TILT_DEG
            height = 1 - P[0, 1] / frame.shape[0]          # 0 = bottom, 1 = top
            volume = float(np.clip(MIN_VOLUME + (1 - MIN_VOLUME) * (height - 0.2) / 0.6, MIN_VOLUME, 1))
            notes, chord = chord_for(gesture, swap)
            if synth:
                synth.set(notes, volume)

            lines = [f"{hand} hand  gesture (PCA): {gesture}   rule count: {rule_count}",
                     f"chord: {chord}   tilt: {tilt:+.0f} deg{'  (swap)' if swap else ''}",
                     f"volume: {volume:.2f}   nearest-centroid distance: {dist.min():.2f}"]
        elif time.time() - last_seen > HOLD_SECONDS:
            history.clear()
            if synth:
                synth.set(None, 0)
            lines = ["no hand"]
        else:
            lines = ["(hand lost - holding chord)"]

        for i, text in enumerate(lines):
            cv2.putText(frame, text, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Gesture chords", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if synth:
        synth.stop()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
