# Hand Gesture Chords

Show 1–5 fingers to your webcam and the browser plays a chord. Tilt your hand to swap major/minor, and raise or lower it to change the volume.

**Live page:** open `index.html` through GitHub Pages (Settings → Pages). It needs a webcam and runs entirely in the browser.

## What's here

| Path | What it is |
|---|---|
| `index.html` | Browser version: MediaPipe hand tracking + the same normalization, PCA projection, nearest-centroid classifier and chord synth as the Python demo |
| `model.json` | The trained PCA model (`mu`, `V`, `C`, k = 7) converted from `python/model.npz` |
| `python/` | The original Python project: capture, train, synth and live demo (see `python/README.md`) |
| `figures/` | Training figures produced by `python/train.py` |

The browser port was checked against the Python code on 300 synthetic hands: the same gesture, finger count and chord on every one.

The recorded landmark data (`python/data/`) is not included.

Inspired by Gesture Synth by Eric Wei (indecisiveeric.com). This is our own implementation.
