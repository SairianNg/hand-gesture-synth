"""
Step 1 - record labelled hand landmarks to data/landmarks.csv

    python capture.py --person sai

Keys:  0-5  record gesture with that many fingers up (0 = fist ... 5 = open hand)
       q    quit
After you press a key you get 1.5 s to make the gesture, then it records
--frames frames. While it records, move your hand around: closer/farther,
tilted, left/right. Varied data = a classifier that works on demo day.

Raw pixel coordinates are saved (not normalized), so you can change the
normalization later without recording again.
"""
import argparse
import csv
import os
import time

import cv2

from hand import GESTURES, HandTracker, csv_header, draw_hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="who is recording, e.g. sai")
    ap.add_argument("--frames", type=int, default=200, help="frames per recording")
    ap.add_argument("--out", default="data/landmarks.csv")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(csv_header())

    cap = cv2.VideoCapture(args.camera)
    tracker = HandTracker()
    counts = {g: 0 for g in GESTURES}
    label, remaining, start_at = None, 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not available. Try --camera 1")
            break
        frame = cv2.flip(frame, 1)          # selfie view
        det = tracker.detect(frame)

        if det is not None:
            P, hand = det
            draw_hand(frame, P)
            if label is not None and time.time() >= start_at and remaining > 0:
                writer.writerow([args.person, label, hand] + [f"{v:.3f}" for v in P.reshape(-1)])
                remaining -= 1
                counts[label] += 1
                if remaining == 0:
                    print(f"done: {label}  (this session: {counts[label]} frames)")
                    label = None

        if label is None:
            status = "Press 0-5 to record, q to quit"
        elif time.time() < start_at:
            status = f"Get ready: {label}"
        else:
            status = f"RECORDING {label}: {remaining} left"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        summary = "  ".join(f"{g}:{n}" for g, n in counts.items())
        cv2.putText(frame, summary, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("capture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if label is None and ord("0") <= key <= ord("5"):
            label = GESTURES[key - ord("0")]
            remaining = args.frames
            start_at = time.time() + 1.5

    f.close()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
